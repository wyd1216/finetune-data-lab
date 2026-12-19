"""Tests for jats_dom AST spans, pmc-single-case-5, pmc-case-phase-3, and v1-v4/v1-v2 replay."""
from __future__ import annotations

import copy
import hashlib
import json

import pytest

from finetune_data_lab.case_evidence import (
    CASE_LINKAGE_VERSION,
    JATS_DOM_CASE_LINKAGE_VERSION,
    SINGLE_MODALITY_CASE_LINKAGE_VERSION,
    assemble_single_case,
    inspect_single_case,
    verify_case_linkage,
)
from finetune_data_lab.case_phase import (
    CASE_PHASE_VERSION,
    JATS_DOM_CASE_PHASE_VERSION,
    LEGACY_CASE_PHASE_VERSION,
    PHASE_RULES_SHA256,
    PHASE_RULES_SHA256_BY_VERSION,
    _body_scopes,
    build_phase_receipt,
    verify_phase_receipt,
)
from finetune_data_lab.jats_dom import extract_document_bindings, is_panel_limited, iter_paths_and_parents
from finetune_data_lab.models import EvidenceRecord, ImageRef
from finetune_data_lab.xml_safe import parse_xml_bytes

XML_URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC777.1/article.xml?md5=receipt"


def _sha(value: str | bytes) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def _jats(paragraphs: list[str], figs: list[tuple[str, str]], *, pmcid: str = "PMC777") -> bytes:
    fig_xml = "".join(
        f'<fig id="{fid}"><caption><p>{cap}</p></caption><graphic href="{fid}.png"/></fig>'
        for fid, cap in figs
    )
    body_p = "".join(f"<p>{p}</p>" for p in paragraphs)
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<article article-type="case-report"><front><article-meta>'
        f'<article-id pub-id-type="pmcid">{pmcid}</article-id>'
        f'<title-group><article-title>Bone lesion report</article-title></title-group>'
        f'</article-meta></front><body><sec><title>Case Presentation</title>'
        f'{body_p}{fig_xml}</sec></body></article>'
    ).encode("utf-8")


def _fig_records(figs: list[tuple[str, str]], *, pmcid: str = "PMC777") -> list[EvidenceRecord]:
    out = []
    for fid, cap in figs:
        source_id = f"{pmcid}.1:{fid}"
        out.append(EvidenceRecord(
            id="pmc-" + _sha(source_id)[:24],
            source="pmc",
            source_id=source_id,
            url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
            license="cc-by-4.0",
            evidence=cap,
            images=[ImageRef(path=f"/synthetic/{fid}.png", sha256=_sha(f"{pmcid}:{fid}"))],
            group_id=f"pmc:{pmcid}",
            metadata={
                "pmcid": pmcid,
                "version": f"{pmcid}.1",
                "figure_id": fid,
                "xml_url": XML_URL,
                "global_document_keys": [f"pmcid:{pmcid}"],
                "image_urls": [f"https://pmc-oa-opendata.s3.amazonaws.com/{pmcid}.1/{fid}.png"],
            },
        ))
    return out


def test_nested_tags_multi_rid_duplicate_display_and_panel_slice():
    raw = _jats(
        [
            'A 22-year-old man presented with swelling. CT showed a 3 cm<sup>2</sup> lesion (<xref ref-type="fig" rid="F1"><bold>Figure</bold> <italic>1</italic></xref>(<italic>A</italic>)).',
            'Combined views (<xref ref-type="fig" rid="F1 F2"><bold>Figures 1</bold> and <italic>2</italic></xref>) show the mass.',
            'Grade 1 pain on day 1 (<xref ref-type="fig" rid="F1">1</xref>) and soft tissue mass (<xref ref-type="fig" rid="F2">1</xref>).',
            'Whole radiograph (<xref ref-type="fig" rid="F1">Figure 1</xref>) a lesion was noted later.',
            'Inner panel (<xref ref-type="fig" rid="F1">Figure 1A</xref>) and spaced (<xref ref-type="fig" rid="F2">2</xref> (b)) and range (<xref ref-type="fig" rid="F2">2</xref>A–C).',
            'Inline float <fig id="F3"><caption><p>Preoperative CT scan.</p></caption><graphic href="F3.png"/></fig> (<xref ref-type="fig" rid="F3">Fig.  3</xref>(A)) seen.',
        ],
        [
            ("F1", "Preoperative CT scan of the femur."),
            ("F2", "Preoperative radiograph of the femur."),
        ],
    )
    out = extract_document_bindings(raw)
    by_p = [p["text"] for p in out["paragraphs"]]
    assert by_p[0].endswith("(Figure 1(A)).")
    assert "Preoperative CT scan." not in by_p[5]

    p0_span = [s for s in out["xref_spans"] if s["paragraph_locator"].endswith("/p[1]")][0]
    assert by_p[0][p0_span["span"][0] : p0_span["span"][1]] == "Figure 1"
    assert p0_span["scope_coverage"] == "panel_limited"

    p1_span = [s for s in out["xref_spans"] if s["paragraph_locator"].endswith("/p[2]")][0]
    assert p1_span["rids"] == ["F1", "F2"]
    assert p1_span["scope_coverage"] == "whole_figure_reference"

    p2_spans = [s for s in out["xref_spans"] if s["paragraph_locator"].endswith("/p[3]")]
    assert [(s["rids"], s["scope_coverage"]) for s in p2_spans] == [
        (["F1"], "whole_figure_reference"),
        (["F2"], "whole_figure_reference"),
    ]

    p3_span = [s for s in out["xref_spans"] if s["paragraph_locator"].endswith("/p[4]")][0]
    assert p3_span["scope_coverage"] == "whole_figure_reference"

    p4_spans = [s for s in out["xref_spans"] if s["paragraph_locator"].endswith("/p[5]")]
    assert all(s["scope_coverage"] == "panel_limited" for s in p4_spans)

    p5_span = [s for s in out["xref_spans"] if s["paragraph_locator"].endswith("/p[6]")][0]
    assert p5_span["scope_coverage"] == "panel_limited"
    assert not is_panel_limited("Figure 1", "Figure 1 a lesion", (0, 8))
    assert is_panel_limited("Figure 1", "Figure 1(A)", (0, 8))


def test_jats_dom_rejects_malicious_xml_and_handles_depth_128_iteratively():
    with pytest.raises(ValueError):
        extract_document_bindings(b'<!DOCTYPE article [<!ENTITY e "x">]><article/>')
    nested = b"<article>" + b"<sec>" * 127 + b"</sec>" * 127 + b"</article>"
    paths, parents = iter_paths_and_parents(parse_xml_bytes(nested))
    assert len(paths) == 128
    assert len(parents) == 127


def test_pmc_single_case_5_and_phase_3_round_trip_and_tamper_checks():
    figs = [("F1", "CT scan of the distal femur."), ("F2", "Radiograph of the distal femur.")]
    raw = _jats(
        [
            'A 31-year-old woman presented with pain. Preoperative imaging in Fig. <xref ref-type="fig" rid="F1"><bold>1</bold></xref>(<italic>A</italic>) showed a lesion.',
            'Preoperative view (<xref ref-type="fig" rid="F2">1</xref>) and note <xref ref-type="fig" rid="F1">1</xref> appear distinct.',
        ],
        figs,
    )
    inspected = inspect_single_case(raw, version=JATS_DOM_CASE_LINKAGE_VERSION)
    assert "xref_spans" in inspected
    assembled, issues = assemble_single_case(raw, _fig_records(figs), xml_url=XML_URL, version=JATS_DOM_CASE_LINKAGE_VERSION)
    assert not issues and len(assembled) == 1
    record = assembled[0]
    linkage = record.metadata["case_linkage"]
    assert linkage["version"] == JATS_DOM_CASE_LINKAGE_VERSION
    assert "xref_spans" in linkage
    assert all("xref_span" in row for row in linkage["figure_reference_bindings"])
    verify_case_linkage(record, raw)

    # Tampering xref_spans must fail verification even if linkage_sha256 is resigned.
    tampered = copy.deepcopy(record)
    tampered.metadata["case_linkage"]["xref_spans"][0]["scope_coverage"] = "whole_figure_reference"
    body = {k: v for k, v in tampered.metadata["case_linkage"].items() if k != "linkage_sha256"}
    tampered.metadata["case_linkage"]["linkage_sha256"] = _sha(
        json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
    with pytest.raises(ValueError, match="xref_spans"):
        verify_case_linkage(tampered, raw)

    # Phase 3 reads exact DOM spans: p1 F1 is panel_limited (so preoperative does not cover whole figure).
    receipt_v3 = build_phase_receipt(record, version=JATS_DOM_CASE_PHASE_VERSION)
    assert receipt_v3["version"] == JATS_DOM_CASE_PHASE_VERSION
    assert receipt_v3["rules_sha256"] == PHASE_RULES_SHA256_BY_VERSION[JATS_DOM_CASE_PHASE_VERSION]
    verify_phase_receipt(record, receipt_v3)
    f1_receipt = next(r for r in receipt_v3["figure_receipts"] if r["figure_id"] == "F1")
    p1_scope = next(s for s in f1_receipt["xref_scopes"] if s["paragraph_locator"].endswith("/p[1]"))
    assert p1_scope["scope_coverage"] == "panel_limited"
    assert f1_receipt["whole_figure_pre_treatment_assertion"] is False

    # Legacy v2 regex fails to uniquely match repeated "1" labels in p2, whereas v3 resolves them cleanly.
    _, v2_blind = _body_scopes(linkage, version=CASE_PHASE_VERSION)
    _, v3_blind = _body_scopes(linkage, version=JATS_DOM_CASE_PHASE_VERSION)
    assert any(b["reason"] == "xref_text_not_uniquely_matched_in_figure_citations" for b in v2_blind)
    assert not any(b["reason"] == "xref_text_not_uniquely_matched_in_figure_citations" for b in v3_blind)

    # Defaults stay pinned to v3/v4 and phase v2; v1-v4 carry no xref_spans keys.
    assert CASE_LINKAGE_VERSION == "pmc-single-case-3"
    assert SINGLE_MODALITY_CASE_LINKAGE_VERSION == "pmc-single-case-4"
    assert CASE_PHASE_VERSION == "pmc-case-phase-2"
    assert LEGACY_CASE_PHASE_VERSION == "pmc-case-phase-1"
    assert PHASE_RULES_SHA256_BY_VERSION[LEGACY_CASE_PHASE_VERSION] == PHASE_RULES_SHA256

    v4_recs, v4_issues = assemble_single_case(raw, _fig_records(figs), xml_url=XML_URL, version=SINGLE_MODALITY_CASE_LINKAGE_VERSION)
    assert not v4_issues and len(v4_recs) == 1
    assert "xref_spans" not in v4_recs[0].metadata["case_linkage"]
    assert all("xref_span" not in row for row in v4_recs[0].metadata["case_linkage"]["figure_reference_bindings"])
    # Phase 3 gracefully accepts legacy v4 records without xref_spans.
    legacy_p3 = build_phase_receipt(v4_recs[0], version=JATS_DOM_CASE_PHASE_VERSION)
    verify_phase_receipt(v4_recs[0], legacy_p3)

    with pytest.raises(ValueError, match="Unsupported"):
        inspect_single_case(raw, version="pmc-single-case-6")
