"""Synthetic regression tests for PR-D1 leakage-isolation and verifier fixes.

All fixtures are strictly synthetic; zero real patient data, images, or secrets.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import io
import json
import shutil
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from finetune_data_lab import (
    bone_diagnosis as diag,
    bone_diagnosis_expansion as exp,
    case_cohort as cohort,
    curated_source,
    detection_export,
    export,
    localization,
    localization_export,
    package_audit,
    quality,
    rrg_history,
    source_recipes,
    spine_trial_framework as stf,
    uls_voi_batch as uls_batch,
    uls_voi_trial as uls_trial,
)
from finetune_data_lab.case_diagnosis import (
    DiagnosisExtraction, DiagnosisReview, export_diagnosis, rows as diag_rows, sha, verify_diagnosis_export,
)
from finetune_data_lab.case_evidence import SINGLE_MODALITY_CASE_LINKAGE_VERSION, assemble_single_case
from finetune_data_lab.diagnosis_sources import assemble_single_case as diag_assemble
from finetune_data_lab.models import EvidenceRecord, ImageRef
from finetune_data_lab.rrg import jsonl
from finetune_data_lab.storage import digest, read_json, write_json

from test_case_diagnosis import FakeRunner
from test_case_evidence import XML_URL, records as case_records, xml as case_xml
from test_case_source_integration import publish_case, rehash as rehash_case
import test_btxrd_corpus as btxrd_prepared
import test_btxrd_curation as btxrd_curated
from test_entity_cohort_adversarial import entity_value, receipt as cohort_receipt
from test_package_audit import qa_package
from test_spine_trial_framework import fixture as spine_fixture
from test_uls_voi_batch import make as make_uls_batch, rows as uls_rows


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bytes_sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_gray16_png(value: int, *, size=(8, 8), compress_level=6, chunk: tuple[bytes, bytes] | None = None,
                     gamma=None, icc_profile=None, transparency=None) -> bytes:
    buf = io.BytesIO()
    arr = np.full(size, value, dtype=np.uint16)
    kwargs = {"compress_level": compress_level}
    if gamma is not None:
        kwargs["gamma"] = gamma
    if icc_profile is not None:
        kwargs["icc_profile"] = icc_profile
    if transparency is not None:
        kwargs["transparency"] = transparency
    Image.fromarray(arr).save(buf, format="PNG", **kwargs)
    raw = buf.getvalue()
    if chunk is not None:
        ctype, cdata = chunk
        length = struct.pack(">I", len(cdata))
        crc = struct.pack(">I", zlib.crc32(ctype + cdata) & 0xFFFFFFFF)
        # Insert right after IHDR chunk (8-byte sig + 4-byte len + 4-byte type + 13-byte data + 4-byte crc = 33).
        raw = raw[:33] + length + ctype + cdata + crc + raw[33:]
    return raw


def _make_16bit_png_bytes(mode: str, color_type: int) -> bytes:
    """Create a valid 16-bit PNG for RGB (ct=2), LA (ct=4), or RGBA (ct=6)."""
    width, height = 4, 4
    channels = {2: 3, 4: 2, 6: 4}[color_type]
    scanlines = bytearray()
    for y in range(height):
        scanlines.append(0)  # filter type 0
        for x in range(width):
            for c in range(channels):
                scanlines.extend(struct.pack(">H", (1000 + y * 200 + x * 50 + c * 300) % 65535))
    def png_chunk(ctype: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(
            ">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", width, height, 16, color_type, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n"
            + png_chunk(b"IHDR", ihdr)
            + png_chunk(b"IDAT", zlib.compress(bytes(scanlines)))
            + png_chunk(b"IEND", b""))


def _build_diag_case(tmp_path: Path, pmcid: str, split: str, *, doi: str | None = None,
                     extra_dois: list[str] | None = None, colors=((100, 20, 30), (200, 20, 30)),
                     use_diag_source: bool = False):
    raw = case_xml().replace(b"PMC123", pmcid.encode()).replace(
        b"Biopsy reported a source diagnosis. This is reference evidence only.",
        b"Histopathology of the bone lesion confirmed osteoblastoma.",
    )
    meta_dois = []
    if doi:
        meta_dois.append(doi)
    if extra_dois:
        meta_dois.extend(extra_dois)
    xml_path = tmp_path / f"{pmcid}.xml"
    xml_path.write_bytes(raw)
    source = case_records(raw)
    for i, rec in enumerate(source):
        rec.id = "pmc-" + _bytes_sha(rec.source_id.replace("PMC123", pmcid).encode())[:24]
        rec.source_id = rec.source_id.replace("PMC123", pmcid)
        rec.group_id = f"pmc:{pmcid}"
        rec.metadata = {k: (v.replace("PMC123", pmcid) if isinstance(v, str) else v) for k, v in rec.metadata.items()}
        rec.metadata["global_document_keys"] = [f"pmcid:{pmcid}"]
        rec.metadata["image_urls"] = [u.replace("PMC123", pmcid) for u in rec.metadata["image_urls"]]
        img = tmp_path / f"{pmcid}-{i}.png"
        Image.new("RGB", (64, 64), colors[i]).save(img)
        rec.images = [ImageRef(path=str(img), sha256=sha(img))]
    if use_diag_source:
        assembled, issues = diag_assemble(raw, source, xml_url=XML_URL.replace("PMC123", pmcid))
    else:
        assembled, issues = assemble_single_case(raw, source, xml_url=XML_URL.replace("PMC123", pmcid),
                                                 version=SINGLE_MODALITY_CASE_LINKAGE_VERSION)
    assert not issues, issues
    record = assembled[0]
    record.split = split
    paragraphs = (record.metadata.get("diagnosis_linkage") or record.metadata["case_linkage"])["reference_only_paragraphs"]
    q = lambda idx: {"locator": paragraphs[idx]["locator"], "quote": paragraphs[idx]["text"]}
    response = DiagnosisExtraction(
        eligible=True, reason="Synthetic test", source_diagnosis="osteoblastoma", diagnosis_zh="骨母细胞瘤",
        reference_type="pathology_confirmed", diagnosis_evidence=[q(2)], confirmation_evidence=[q(2)],
        bone_relation_evidence=[q(2)],
        selected_images=[{"image_index": i, "same_lesion_evidence": q(1)} for i in range(2)],
        context=[{"kind": "age", "text_zh": "21岁", "evidence": q(0), "timing": "presentation"}],
        source_conflict=False,
    )
    review = DiagnosisReview(**{key: [] if key == "reasons" else True for key in DiagnosisReview.model_fields})
    preflight = {
        "status": "preflight_passed", "pmcid": pmcid, "prefix": f"{pmcid}.1/",
        "metadata": {"doi": doi} if doi else {},
        "original_attribution": {"dois": [{"text": d} for d in meta_dois]},
        "original_xml_path": str(xml_path), "original_xml_sha256": sha(xml_path),
    }
    assignment = {
        "pmcid": pmcid, "partition": split, "exclusion_reasons": [],
        "document_keys": [f"pmcid:{pmcid}"], "group_key": f"group-{pmcid}",
        "index_hint_priority": [True],
    }
    return {"pmcid": pmcid, "split": split, "record": record, "raw": raw, "xml_path": xml_path,
            "response": response, "review": review, "preflight": preflight, "assignment": assignment}


# ---------------------------------------------------------------------------
# #1 & #13: bone_diagnosis.py & bone_diagnosis_expansion.py DOI / pixel ledger
# ---------------------------------------------------------------------------

def test_issue1_single_run_blocks_third_article_after_cross_split_eviction(tmp_path, monkeypatch):
    for order in (("train", "test", "test"), ("test", "train", "train")):
        sub = tmp_path / ("-".join(order))
        sub.mkdir()
        s0, s1, s2 = order
        c1 = _build_diag_case(sub, "PMC401", s0, doi="10.1234/leaka", extra_dois=["10.1234/extra"],
                              colors=((10, 20, 30), (11, 20, 30)))
        c2 = _build_diag_case(sub, "PMC402", s1, doi="10.1234/leaka", colors=((20, 30, 40), (21, 30, 40)))
        c3 = _build_diag_case(sub, "PMC403", s1, doi="10.1234/leaka", colors=((30, 40, 50), (31, 40, 50)))
        c4 = _build_diag_case(sub, "PMC404", s0, doi="10.1234/extra", colors=((40, 50, 60), (41, 50, 60)))
        cases = {c["pmcid"]: c for c in (c1, c2, c3, c4)}
        selection = {"assignments": [c["assignment"] for c in (c1, c2, c3, c4)]}
        sel_path = sub / "selection.json"; write_json(sel_path, selection)
        bench_path = sub / "bench.json"; write_json(bench_path, {"images": [{"sha256": "0" * 64, "pixel_sha256": "0" * 64}]})
        monkeypatch.setattr(diag, "verify_trial_candidates", lambda p, s=selection: s)
        monkeypatch.setattr(diag, "freeze_queue", lambda *a, q=[c["assignment"] for c in (c1, c2, c3, c4)]: q)
        monkeypatch.setattr(diag, "preflight_pmc_document", lambda pmcid, *a, cs=cases, **k: cs[pmcid]["preflight"])
        monkeypatch.setattr(diag, "_pmc_licensed_figures", lambda pmcid, *a, cs=cases, **k: [cs[pmcid]["record"].model_copy(deep=True)])
        runner = FakeRunner(c1["response"], c1["review"], sub / "fake")
        report = diag.run_bone_diagnosis(
            diag.DiagnosisConfig(candidate_manifest=str(sel_path), benchmark_manifest=str(bench_path),
                                 target_cases=4, max_documents=4),
            "synthetic", sub / "run", runner_factory=lambda *a, r=runner: r,
        )
        assert report["accepted_cases"] == 0
        state = read_json(sub / "run/state.json")
        assert state["seen_documents"]["doi:10.1234/leaka"] == {"pmcid": "PMC401", "split": s0}
        assert {"doi:10.1234/leaka", "doi:10.1234/extra", "pmcid:PMC401", "pmcid:PMC402", "pmcid:PMC403", "pmcid:PMC404"} <= set(state["blocked_documents"])
        assert diag_rows(sub / "run/dataset/cases.jsonl") == []


@pytest.mark.parametrize("parent_split,child_split", [("test", "train"), ("train", "test")])
def test_issue1_continuation_blocks_third_article_and_preserves_seen_documents(tmp_path, monkeypatch, parent_split, child_split):
    p_case = _build_diag_case(tmp_path, "PMC201", parent_split, doi="10.1234/leaka",
                              extra_dois=["10.1234/linked"], colors=((10, 20, 30), (11, 20, 30)))
    c2 = _build_diag_case(tmp_path, "PMC202", child_split, doi="10.1234/leaka",
                          colors=((20, 30, 40), (21, 30, 40)), use_diag_source=True)
    c3 = _build_diag_case(tmp_path, "PMC203", child_split, doi="10.1234/leaka",
                          colors=((30, 40, 50), (31, 40, 50)), use_diag_source=True)
    c4 = _build_diag_case(tmp_path, "PMC204", parent_split, doi="10.1234/linked",
                          colors=((40, 50, 60), (41, 50, 60)), use_diag_source=True)
    cases = {c["pmcid"]: c for c in (p_case, c2, c3, c4)}
    selection = {"assignments": [c["assignment"] for c in (p_case, c2, c3, c4)]}
    sel_path = tmp_path / "selection.json"; write_json(sel_path, selection)
    bench_path = tmp_path / "bench.json"; write_json(bench_path, {"images": [{"sha256": "0" * 64, "pixel_sha256": "0" * 64}]})
    monkeypatch.setattr(diag, "verify_trial_candidates", lambda p: selection)
    monkeypatch.setattr(diag, "freeze_queue", lambda *a: [p_case["assignment"]])
    monkeypatch.setattr(diag, "preflight_pmc_document", lambda pmcid, *a, **k: cases[pmcid]["preflight"])
    monkeypatch.setattr(diag, "_pmc_licensed_figures", lambda pmcid, *a, **k: [cases[pmcid]["record"].model_copy(deep=True)])
    parent = tmp_path / "parent"
    p_runner = FakeRunner(p_case["response"], p_case["review"], tmp_path / "p-fake")
    diag.run_bone_diagnosis(diag.DiagnosisConfig(candidate_manifest=str(sel_path), benchmark_manifest=str(bench_path),
                                                 target_cases=7, max_documents=1),
                            "synthetic", parent, runner_factory=lambda *a: p_runner)
    monkeypatch.setattr(exp, "verify_trial_candidates", lambda p: selection)
    monkeypatch.setattr(exp, "continuation_queue", lambda *a: [c2["assignment"], c3["assignment"], c4["assignment"]])
    monkeypatch.setattr(exp, "preflight_pmc_document", lambda pmcid, *a, **k: cases[pmcid]["preflight"])
    monkeypatch.setattr(exp, "_collect", lambda pf, *a, **k: [cases[pf["pmcid"]]["record"].model_copy(deep=True)])
    child = tmp_path / "child"
    c_runner = FakeRunner(c2["response"], c2["review"], tmp_path / "c-fake")
    report = exp.expand_bone_diagnosis(
        exp.ExpansionConfig(continue_from=str(parent), candidate_manifest=str(sel_path),
                            benchmark_manifest=str(bench_path), target_cases=4, max_documents=4),
        "synthetic", child, runner_factory=lambda *a: c_runner,
    )
    assert report["accepted_cases"] == 0
    state = read_json(child / "state.json")
    assert state["seen_documents"]["doi:10.1234/leaka"] == {"pmcid": "PMC201", "split": parent_split}
    assert "doi:10.1234/linked" in state["blocked_documents"]
    assert diag_rows(child / "dataset/cases.jsonl") == []


def test_issue1_parent_preflight_only_rejection_cannot_be_overwritten(tmp_path, monkeypatch):
    p_case = _build_diag_case(tmp_path, "PMC601", "test", doi="10.1234/preflight", colors=((10, 20, 30), (11, 20, 30)))
    c2 = _build_diag_case(tmp_path, "PMC602", "train", doi="10.1234/preflight",
                          colors=((20, 30, 40), (21, 30, 40)), use_diag_source=True)
    c3 = _build_diag_case(tmp_path, "PMC603", "train", doi="10.1234/preflight",
                          colors=((30, 40, 50), (31, 40, 50)), use_diag_source=True)
    cases = {c["pmcid"]: c for c in (p_case, c2, c3)}
    selection = {"assignments": [c["assignment"] for c in (p_case, c2, c3)]}
    sel_path = tmp_path / "selection.json"; write_json(sel_path, selection)
    bench_path = tmp_path / "bench.json"; write_json(bench_path, {"images": [{"sha256": "0" * 64, "pixel_sha256": "0" * 64}]})
    monkeypatch.setattr(diag, "verify_trial_candidates", lambda p: selection)
    monkeypatch.setattr(diag, "freeze_queue", lambda *a: [p_case["assignment"]])
    monkeypatch.setattr(diag, "preflight_pmc_document", lambda pmcid, *a, **k: cases[pmcid]["preflight"])
    monkeypatch.setattr(diag, "_pmc_licensed_figures", lambda pmcid, *a, **k: [])  # Rejected before accept.
    parent = tmp_path / "parent"
    diag.run_bone_diagnosis(diag.DiagnosisConfig(candidate_manifest=str(sel_path), benchmark_manifest=str(bench_path),
                                                 target_cases=7, max_documents=1),
                            "synthetic", parent, runner_factory=lambda *a: FakeRunner(p_case["response"], p_case["review"], tmp_path / "pf"))
    monkeypatch.setattr(exp, "verify_trial_candidates", lambda p: selection)
    monkeypatch.setattr(exp, "continuation_queue", lambda *a: [c2["assignment"], c3["assignment"]])
    monkeypatch.setattr(exp, "preflight_pmc_document", lambda pmcid, *a, **k: cases[pmcid]["preflight"])
    monkeypatch.setattr(exp, "_collect", lambda pf, *a, **k: [cases[pf["pmcid"]]["record"].model_copy(deep=True)])
    child = tmp_path / "child"
    report = exp.expand_bone_diagnosis(
        exp.ExpansionConfig(continue_from=str(parent), candidate_manifest=str(sel_path),
                            benchmark_manifest=str(bench_path), target_cases=3, max_documents=3),
        "synthetic", child, runner_factory=lambda *a: FakeRunner(c2["response"], c2["review"], tmp_path / "cf"),
    )
    assert report["accepted_cases"] == 0
    state = read_json(child / "state.json")
    assert state["seen_documents"]["doi:10.1234/preflight"] == {"pmcid": "PMC601", "split": "test"}
    assert "doi:10.1234/preflight" in state["blocked_documents"]


def test_issue1_legacy_state_without_document_fields_resumes_safely():
    legacy = {"accepted": [], "seen_pixels": {}, "blocked_pixels": []}
    selection = {"assignments": []}
    diag._apply_document_gate(legacy, "PMC1", "train", ["pmcid:PMC1", "doi:10.1234/x"], selection)
    assert legacy["seen_documents"]["doi:10.1234/x"] == {"pmcid": "PMC1", "split": "train"}
    assert legacy["blocked_documents"] == []
    with pytest.raises(ValueError, match="known_collected_document_cross_partition"):
        diag._apply_document_gate(legacy, "PMC2", "test", ["pmcid:PMC2", "doi:10.1234/x"], selection)
    assert legacy["seen_documents"]["doi:10.1234/x"] == {"pmcid": "PMC1", "split": "train"}
    assert "doi:10.1234/x" in legacy["blocked_documents"]


@pytest.mark.parametrize("mode", ["doi", "pixel"])
def test_issue13_continuation_after_parent_quarantine_inherits_blocklists(tmp_path, monkeypatch, mode):
    c1 = _build_diag_case(tmp_path, "PMC101", "train", doi="10.1234/q" if mode == "doi" else None,
                          colors=((10, 20, 30), (11, 20, 30)))
    c2 = _build_diag_case(
        tmp_path, "PMC102", "test" if mode == "doi" else "train",
        doi="10.1234/q" if mode == "doi" else None,
        colors=((10, 20, 30), (21, 30, 40)) if mode == "pixel" else ((20, 30, 40), (21, 30, 40)),
    )
    c3 = _build_diag_case(tmp_path, "PMC103", "train", colors=((50, 60, 70), (51, 60, 70)))
    c4 = _build_diag_case(tmp_path, "PMC104", "train", colors=((80, 90, 100), (81, 90, 100)), use_diag_source=True)
    c5 = _build_diag_case(
        tmp_path, "PMC105", "train",
        doi="10.1234/q" if mode == "doi" else None,
        colors=((10, 20, 30), (120, 130, 140)) if mode == "pixel" else ((110, 120, 130), (111, 120, 130)),
        use_diag_source=True,
    )
    cases = {c["pmcid"]: c for c in (c1, c2, c3, c4, c5)}
    selection = {"assignments": [c["assignment"] for c in (c1, c2, c3, c4, c5)]}
    sel_path = tmp_path / "selection.json"; write_json(sel_path, selection)
    bench_path = tmp_path / "bench.json"; write_json(bench_path, {"images": [{"sha256": "0" * 64, "pixel_sha256": "0" * 64}]})
    monkeypatch.setattr(diag, "verify_trial_candidates", lambda p: selection)
    monkeypatch.setattr(diag, "freeze_queue", lambda *a: [c1["assignment"], c2["assignment"], c3["assignment"]])
    monkeypatch.setattr(diag, "preflight_pmc_document", lambda pmcid, *a, **k: cases[pmcid]["preflight"])
    monkeypatch.setattr(diag, "_pmc_licensed_figures", lambda pmcid, *a, **k: [cases[pmcid]["record"].model_copy(deep=True)])
    parent = tmp_path / "parent"
    diag.run_bone_diagnosis(diag.DiagnosisConfig(candidate_manifest=str(sel_path), benchmark_manifest=str(bench_path),
                                                 target_cases=5, max_documents=3),
                            "synthetic", parent, runner_factory=lambda *a: FakeRunner(c1["response"], c1["review"], tmp_path / "pf"))
    assert len(diag_rows(parent / "dataset/cases.jsonl")) == 1  # Only PMC103 survived.

    monkeypatch.setattr(exp, "verify_trial_candidates", lambda p: selection)
    monkeypatch.setattr(exp, "continuation_queue", lambda *a: [c4["assignment"], c5["assignment"]])
    monkeypatch.setattr(exp, "preflight_pmc_document", lambda pmcid, *a, **k: cases[pmcid]["preflight"])
    monkeypatch.setattr(exp, "_collect", lambda pf, *a, **k: [cases[pf["pmcid"]]["record"].model_copy(deep=True)])
    child = tmp_path / "child"
    report = exp.expand_bone_diagnosis(
        exp.ExpansionConfig(continue_from=str(parent), candidate_manifest=str(sel_path),
                            benchmark_manifest=str(bench_path), target_cases=5, max_documents=2),
        "synthetic", child, runner_factory=lambda *a: FakeRunner(c4["response"], c4["review"], tmp_path / "cf"),
    )
    assert report["inherited_cases"] == 1 and report["new_accepted_cases"] == 1 and report["accepted_cases"] == 2
    child_state = read_json(child / "state.json")
    if mode == "doi":
        assert "doi:10.1234/q" in child_state["blocked_documents"]
    else:
        blocked_px = quality.inspect_image(c1["record"].images[0].path)["pixel_sha256"]
        assert blocked_px in child_state["blocked_pixels"]
    outcomes = {o["pmcid"]: o for o in child_state["outcomes"]}
    assert outcomes["PMC104"]["status"] == "accepted"
    assert outcomes["PMC105"]["status"] == "rejected"


def test_issue13_prior_state_fails_closed_when_retained_case_conflicts(tmp_path):
    parent = tmp_path / "parent"
    c1 = _build_diag_case(tmp_path, "PMC701", "train", doi="10.1234/bad")
    c2 = _build_diag_case(tmp_path, "PMC702", "test", doi="10.1234/bad")
    write_json(parent / "preflights/PMC701.json", c1["preflight"])
    write_json(parent / "preflights/PMC702.json", c2["preflight"])
    bad_case = {"case_id": "c1", "split": "train", "document_keys": ["pmcid:PMC701", "doi:10.1234/bad"],
                "record": c1["record"].model_dump(mode="json")}
    diag._checkpoint(parent / "state.json", {
        "accepted": [bad_case],
        "outcomes": [{"pmcid": "PMC701", "split": "train", "status": "accepted"},
                     {"pmcid": "PMC702", "split": "test", "status": "rejected"}],
    })
    with pytest.raises(ValueError, match="Parent original document cross-partition conflict"):
        exp.prior_state([parent])


# ---------------------------------------------------------------------------
# #2: curated_source, source_recipes, localization, localization_export, detection_export
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bucket", ["raw_images", "undecodable_images"])
def test_issue2_quarantined_btxrd_row_matching_raw_or_undecodable_blocks_entire_group(tmp_path, monkeypatch, bucket):
    archive, *_ = btxrd_prepared.material(tmp_path, monkeypatch, corrupt_image=True)
    source, index = tmp_path / "prepared", tmp_path / "quality"
    btxrd_prepared.corpus.prepare_corpus(archive, source)
    btxrd_curated.curation.curate_corpus(source, index)
    invalid = btxrd_curated.read_rows(index / "quarantine.jsonl")[0]
    bad_sha = invalid["image"]["integrity"]["sha256"]
    if bucket == "raw_images":
        bench = {"purpose": "evaluation_only", "images": [], "raw_images_version": "raw-image-identities-1",
                 "raw_images": [{"sha256": bad_sha}]}
    else:
        bench = {"purpose": "evaluation_only", "images": [{"sha256": "0" * 64, "pixel_sha256": "0" * 64}],
                 "undecodable_images": [{"sha256": bad_sha, "pixel_sha256": None}]}
    loaded, report = curated_source.load_btxrd_quality_index(index, benchmark_manifest=bench)
    assert loaded == [] and report["loaded_eligible_records"] == 0
    assert report["benchmark_exclusions"]
    assert bad_sha in report["benchmark_exclusions"][-1]["matched_image_sha256"]

    bench_path = tmp_path / "bench.json"; write_json(bench_path, bench)
    res_recipe = source_recipes.build_source_dataset(index, tmp_path / "recipe-run", target=2,
                                                     benchmark_manifest=bench_path)
    assert res_recipe["accepted_count"] == 0 and res_recipe["status"] == "partial"
    res_loc = localization.build_localization_dataset(index, tmp_path / "loc-run", target=2,
                                                      benchmark_manifest=bench_path)
    assert res_loc["accepted_count"] == 0 and res_loc["status"] == "partial"


def test_issue2_valid_btxrd_row_matching_undecodable_blocks_index_and_verifiers(tmp_path, monkeypatch):
    import test_localization_pipeline as loc_fixtures
    _, index = loc_fixtures.material(tmp_path, monkeypatch)
    valid_row = btxrd_curated.read_rows(index / "eligible.jsonl")[0]
    valid_sha = valid_row["image"]["integrity"]["sha256"]
    bench = {"purpose": "evaluation_only", "images": [{"sha256": "0" * 64, "pixel_sha256": "0" * 64}],
             "undecodable_images": [{"sha256": valid_sha, "pixel_sha256": None}]}
    loaded, report = curated_source.load_btxrd_quality_index(index, benchmark_manifest=bench)
    assert loaded == [] and report["benchmark_exclusions"]

    # Build a clean non-empty localization package, then verify localization_export rejects undecodable_images overlap.
    clean_bench = {"purpose": "evaluation_only", "images": [{"sha256": "f" * 64, "pixel_sha256": "e" * 64}]}
    clean_bench_path = tmp_path / "clean-bench.json"; write_json(clean_bench_path, clean_bench)
    loc_res = localization.build_localization_dataset(index, tmp_path / "loc-clean", target=1,
                                                      benchmark_manifest=clean_bench_path)
    assert loc_res["accepted_count"] == 1
    loc_pkg = Path(loc_res["dataset"])
    report = read_json(loc_pkg / "report.json")
    manifest = read_json(loc_pkg / "manifest.json")
    report["metadata"]["benchmark_manifest"] = bench
    report["metadata"]["execution_request"]["benchmark_manifest_sha256"] = digest(bench)
    report["metadata"]["config_fingerprint"] = digest(report["metadata"]["execution_request"])
    write_json(loc_pkg / "report.json", report)
    manifest["metadata"] = report["metadata"]
    manifest["artifacts"]["report.json"] = sha(loc_pkg / "report.json")
    write_json(loc_pkg / "manifest.json", manifest)
    with pytest.raises(ValueError, match="overlaps evaluation identities"):
        localization_export.verify_localization_export(loc_pkg)


def test_issue2_detection_export_verify_rejects_undecodable_images(tmp_path, monkeypatch):
    import test_localization_pipeline as loc_fixtures
    from finetune_data_lab import detection_pipeline, supervision_audit
    _, index = loc_fixtures.material(tmp_path, monkeypatch)
    audit_dir = tmp_path / "absence-audit"
    supervision_audit.audit_supervision(index, audit_dir)
    loc_res = localization.build_localization_dataset(index, tmp_path / "loc-run", target=1)
    assert loc_res["accepted_count"] == 1
    det_res = detection_pipeline.build_detection_dataset(
        Path(loc_res["dataset"]), index, tmp_path / "det-run", absence_audit=audit_dir,
        positive_target=1, negative_target=1,
    )
    assert det_res["accepted_count"] == 2
    det_pkg = Path(det_res["dataset"])
    valid_sha = btxrd_curated.read_rows(index / "eligible.jsonl")[0]["image"]["integrity"]["sha256"]
    bench = {"purpose": "evaluation_only", "images": [{"sha256": "0" * 64, "pixel_sha256": "0" * 64}],
             "undecodable_images": [{"sha256": valid_sha, "pixel_sha256": None}]}
    # Update manifest/report/request fingerprints to reach the benchmark check in _rederive.
    report = read_json(det_pkg / "report.json")
    report["metadata"]["benchmark_manifest"] = bench
    report["metadata"]["execution_request"]["benchmark_manifest_sha256"] = digest(bench)
    report["metadata"]["config_fingerprint"] = digest(report["metadata"]["execution_request"])
    write_json(det_pkg / "report.json", report)
    manifest = read_json(det_pkg / "manifest.json")
    manifest["metadata"] = report["metadata"]
    manifest["artifacts"]["report.json"] = sha(det_pkg / "report.json")
    write_json(det_pkg / "manifest.json", manifest)
    with pytest.raises(ValueError, match="overlaps evaluation identities"):
        detection_export._rederive(det_pkg, report["metadata"])


# ---------------------------------------------------------------------------
# #3: bone_diagnosis*.py undecodable_images and WebP original_sha256
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bucket", ["raw_images", "undecodable_images"])
@pytest.mark.parametrize("source_field", ["image", "original_sha256"])
def test_issue3_diagnosis_and_expansion_reject_reserved_bytes(tmp_path, monkeypatch, bucket, source_field):
    c1 = _build_diag_case(tmp_path, "PMC801", "train", colors=((12, 34, 56), (78, 90, 12)))
    c2 = _build_diag_case(tmp_path, "PMC802", "train", colors=((22, 44, 66), (88, 99, 11)), use_diag_source=True)
    target_sha = c1["record"].images[0].sha256 if source_field == "image" else "a" * 64
    if source_field == "original_sha256":
        c1["record"].metadata["image_provenance"] = [{"original_sha256": target_sha}]
        c2["record"].metadata["image_provenance"] = [{"original_sha256": "b" * 64}]
    target_sha2 = c2["record"].images[0].sha256 if source_field == "image" else "b" * 64
    if bucket == "raw_images":
        bench = {"purpose": "evaluation_only", "images": [], "raw_images_version": "raw-image-identities-1",
                 "raw_images": [{"sha256": target_sha}, {"sha256": target_sha2}]}
    else:
        bench = {"purpose": "evaluation_only", "images": [{"sha256": "0" * 64, "pixel_sha256": "0" * 64}],
                 "undecodable_images": [{"sha256": target_sha, "pixel_sha256": None},
                                        {"sha256": target_sha2, "pixel_sha256": None}]}
    sel = {"assignments": [c1["assignment"], c2["assignment"]]}
    sel_path = tmp_path / "sel.json"; write_json(sel_path, sel)
    bench_path = tmp_path / "bench.json"; write_json(bench_path, bench)
    monkeypatch.setattr(diag, "verify_trial_candidates", lambda p: sel)
    monkeypatch.setattr(diag, "freeze_queue", lambda *a: [c1["assignment"]])
    monkeypatch.setattr(diag, "preflight_pmc_document", lambda pmcid, *a, **k: c1["preflight"])
    monkeypatch.setattr(diag, "_pmc_licensed_figures", lambda pmcid, *a, **k: [c1["record"].model_copy(deep=True)])
    parent = tmp_path / "parent"
    rep = diag.run_bone_diagnosis(diag.DiagnosisConfig(candidate_manifest=str(sel_path), benchmark_manifest=str(bench_path),
                                                       target_cases=1, max_documents=1),
                                  "synthetic", parent, runner_factory=lambda *a: FakeRunner(c1["response"], c1["review"], tmp_path / "f1"))
    assert rep["accepted_cases"] == 0
    assert read_json(parent / "state.json")["outcomes"][0]["reason"] == "frozen_benchmark_identity_overlap"

    monkeypatch.setattr(exp, "verify_trial_candidates", lambda p: sel)
    monkeypatch.setattr(exp, "continuation_queue", lambda *a: [c2["assignment"]])
    monkeypatch.setattr(exp, "preflight_pmc_document", lambda pmcid, *a, **k: c2["preflight"])
    monkeypatch.setattr(exp, "_collect", lambda *a, **k: [c2["record"].model_copy(deep=True)])
    child = tmp_path / "child"
    rep2 = exp.expand_bone_diagnosis(exp.ExpansionConfig(continue_from=str(parent), candidate_manifest=str(sel_path),
                                                         benchmark_manifest=str(bench_path), target_cases=1, max_documents=1),
                                     "synthetic", child, runner_factory=lambda *a: FakeRunner(c2["response"], c2["review"], tmp_path / "f2"))
    assert rep2["accepted_cases"] == 0
    assert read_json(child / "state.json")["outcomes"][0]["reason"] == "frozen_benchmark_identity_overlap"


# ---------------------------------------------------------------------------
# #4: quality._connected_components dual digest + native_png16 fallback
# ---------------------------------------------------------------------------

def test_issue4_reencoded_gray16_matches_exif_rgb_digest_with_raw_images(tmp_path):
    orig_bytes = _make_gray16_png(1234, compress_level=1)
    reenc_bytes = _make_gray16_png(1234, compress_level=9)
    assert _bytes_sha(orig_bytes) != _bytes_sha(reenc_bytes)
    orig_path = tmp_path / "orig.png"; orig_path.write_bytes(orig_bytes)
    reenc_path = tmp_path / "reenc.png"; reenc_path.write_bytes(reenc_bytes)
    orig_info = quality.inspect_image(orig_path)
    reenc_info = quality.inspect_image(reenc_path)
    assert orig_info["pixel_sha256"] == reenc_info["pixel_sha256"]
    rec = EvidenceRecord(id="rec16", source="synthetic", source_id="rec16", url="https://example.invalid",
                         license="cc0-1.0", evidence="Synthetic 16-bit image", group_id="g16",
                         images=[ImageRef(path=str(reenc_path), sha256=reenc_info["sha256"])])
    bench = {"version": "union-test", "purpose": "evaluation_only",
             "images": [{"sha256": orig_info["sha256"], "pixel_sha256": orig_info["pixel_sha256"]}],
             "raw_images_version": "raw-image-identities-1", "raw_images": [{"sha256": "c" * 64}]}
    kept, issues = quality.exclude_benchmark_groups([rec], bench)
    assert kept == [] and len(issues) == 1
    assert issues[0]["matched_pixel_sha256"] == [orig_info["pixel_sha256"]]


@pytest.mark.parametrize("kind", ["gamma", "srgb", "icc", "trns"])
def test_issue4_gray16_ancillary_chunks_do_not_crash_exclude_benchmark_groups(tmp_path, kind):
    kwargs = {}
    if kind == "gamma":
        kwargs["chunk"] = (b"gAMA", struct.pack(">I", 45455))
    elif kind == "srgb":
        kwargs["chunk"] = (b"sRGB", b"\x00")
    elif kind == "icc":
        kwargs["icc_profile"] = b"\x00" * 16
    else:
        kwargs["transparency"] = 0
    raw = _make_gray16_png(500, **kwargs)
    path = tmp_path / f"{kind}.png"; path.write_bytes(raw)
    info = quality.inspect_image(path)
    rec = EvidenceRecord(id=f"r-{kind}", source="synthetic", source_id=kind, url="https://example.invalid",
                         license="cc0-1.0", evidence="Synthetic ancillary chunk", group_id=f"g-{kind}",
                         images=[ImageRef(path=str(path), sha256=info["sha256"])])
    clean, rejected = quality.normalize_records([rec], "builtin")
    assert len(clean) == 1 and not rejected
    bench = {"purpose": "evaluation_only", "images": [{"sha256": "0" * 64, "pixel_sha256": "1" * 64}],
             "raw_images_version": "raw-image-identities-1", "raw_images": [{"sha256": "2" * 64}]}
    kept, issues = quality.exclude_benchmark_groups(clean, bench)
    assert [r.id for r in kept] == [f"r-{kind}"] and issues == []


def test_issue4_distinct_saturated_gray16_values_do_not_merge(tmp_path):
    recs = []
    for name, val in (("a", 1000), ("b", 1500), ("c", 2000)):
        p = tmp_path / f"{name}.png"; p.write_bytes(_make_gray16_png(val))
        recs.append(EvidenceRecord(id=name, source="synthetic", source_id=name, url="https://example.invalid",
                                   license="cc0-1.0", evidence="Saturated white", group_id=name,
                                   images=[ImageRef(path=str(p), sha256=_bytes_sha(p.read_bytes()))]))
    components, _ = quality._connected_components(recs, native_gray16=True)
    assert len(components) == 3


# ---------------------------------------------------------------------------
# #5: uls_voi_batch.py pre-isolated CT voxel deduplication
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("partial_indices", [(), (0,)])
def test_issue5_pre_isolated_acquired_or_multi_reason_entry_still_dedups_ct_voxels(tmp_path, monkeypatch, partial_indices):
    same = np.full((5, 7, 3), 512.0, dtype=np.float32)
    ids = [f"bone_{100 + i:05d}_lesion_01" for i in range(10)]
    ids[0] = "bone_90000_lesion_99"
    args = make_uls_batch(tmp_path, monkeypatch, ids=ids, arrays={0: same, 3: same}, partial=partial_indices)
    out = tmp_path / "pkg"
    report = uls_batch.build_batch(*args, out)
    decisions = uls_rows(out / "decisions.jsonl")
    assert "official_test_prefix" in decisions[0]["reasons"]
    assert "batch_native_voxel_duplicate_group" in decisions[0]["reasons"]
    assert "batch_native_voxel_duplicate_group" in decisions[3]["reasons"]
    assert report["accepted"] == 8


# ---------------------------------------------------------------------------
# #6: rrg_history.record_images singular "image"
# ---------------------------------------------------------------------------

def test_issue6_record_images_variants_and_dolchid_holdout_audit(tmp_path):
    assert rrg_history.record_images({"images": ["a.png", "b.png"]}) == ["a.png", "b.png"]
    assert rrg_history.record_images({"image": "images/case.png"}) == ["images/case.png"]
    assert rrg_history.record_images({"input": {"image": "images/nested.png"}}) == ["images/nested.png"]
    assert rrg_history.record_images({"images": [], "image": ""}) == []
    assert rrg_history.record_images({"input": "not-a-dict"}) == []

    data = tmp_path / "data"; runs = tmp_path / "runs"; runs.mkdir()
    dolchid = data / "benchmarks/dolchid-rrg-cbct-holdout-v1"
    graz = data / "benchmarks/graz-wrist-rrg-holdout-v1"
    for pkg in (dolchid, graz):
        (pkg / "images").mkdir(parents=True)
    shared = b"shared-synthetic-bytes"
    shared_sha = _bytes_sha(shared)
    (dolchid / "images/c1.png").write_bytes(shared)
    (dolchid / "test.jsonl").write_text(jsonl([{"sample_id": "d1", "patient_id": "DOLCHID:1", "split": "test",
                                                "image": "images/c1.png"}]))
    write_json(dolchid / "manifest.json", {"artifacts": {"images/c1.png": {"sha256": shared_sha}}})
    (graz / "images/g1.png").write_bytes(shared)
    (graz / "validation.jsonl").write_text(jsonl([{"sample_id": "g1", "patient_id": "GRAZPEDWRI-DX:1", "split": "validation",
                                                    "images": ["images/g1.png"]}]))
    write_json(graz / "manifest.json", {"files": {"images/g1.png": shared_sha}})
    write_json(data / "catalog.json", {"assets": [
        {"path": "benchmarks/dolchid-rrg-cbct-holdout-v1", "splits": {"test": 1}},
        {"path": "benchmarks/graz-wrist-rrg-holdout-v1", "splits": {"validation": 1}},
    ]})
    history = rrg_history.index(data, runs)
    assert shared_sha in rrg_history.excluded_images(history, "train")
    assert rrg_history.audit(graz, data, runs)["checks_with_known_image_reuse"] == {"validation": 1}
    assert rrg_history.audit(dolchid, data, runs)["checks_with_known_image_reuse"] == {"test": 1}


# ---------------------------------------------------------------------------
# #8: entity_cohort._pure_statement uncertainty modifiers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "The Exampleoma was favored, and its WHO grade II remained uncertain.",
    "The Exampleoma was favoured, and its WHO grade II remained uncertain.",
    "The Exampleoma was probable, and its WHO grade II remained uncertain.",
    "The Exampleoma was probably present, and its WHO grade II remained uncertain.",
    "The Exampleoma was likely, and its WHO grade II remained uncertain.",
    "The Exampleoma was presumed, and its WHO grade II remained uncertain.",
    "The Exampleoma was equivocal, and its WHO grade II remained uncertain.",
    "The Exampleoma was indeterminate, and its WHO grade II remained uncertain.",
    "The Exampleoma cannot be excluded, and its WHO grade II remained uncertain.",
    "The Exampleoma cannot be ruled out, and its WHO grade II remained uncertain.",
    "The Exampleoma was suggestive, and its WHO grade II remained uncertain.",
    "The Exampleoma was unconfirmed, and its WHO grade II remained uncertain.",
    "The Exampleoma was undetermined, and its WHO grade II remained uncertain.",
    "The lesion looked like Exampleoma, but it was favored, and its WHO grade II was uncertain.",
    "The lesion looked like Exampleoma, but it cannot be excluded, and its WHO grade II was uncertain.",
    "Probable Exampleoma, WHO grade II.",
])
def test_issue8_uncertainty_modifiers_block_entity_exemption(text):
    record, raw, value = entity_value(attribute_text=text)
    result = cohort_receipt(record, raw, value)
    assert result["decision"]["attribute_decisions"][0]["status"] == "blocking"
    assert result["decision"]["status"] == "uncertain"
    assert cohort.cohort_decision(result) == "uncertain"


# ---------------------------------------------------------------------------
# #9: spine_trial_framework.py hardening
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_timeout", [float("nan"), float("inf"), float("-inf"), True, False, 0, -5])
def test_issue9_rejects_invalid_timeout_before_creating_output(tmp_path, bad_timeout):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="Invalid framework limits"):
        stf.validate_trial_frameworks(tmp_path, tmp_path, tmp_path, tmp_path, out,
                                      sys.executable, sys.executable, timeout=bad_timeout)
    assert not out.exists()


def test_issue9_implementations_closure_and_no_output_on_failed_parent(tmp_path, monkeypatch):
    for required in ("__init__.py", "spine_trial.py", "spine_reference.py", "spine_geometry.py"):
        assert required in stf.IMPLEMENTATIONS
    dirs = [tmp_path / n for n in ("source", "reference", "trial", "processor")]
    for d in dirs:
        d.mkdir()
    from finetune_data_lab import spine_trial
    monkeypatch.setattr(spine_trial, "verify_trial", lambda *a: {"status": "failed", "accepted": 0})
    out = tmp_path / "out-parent-fail"
    with pytest.raises(ValueError, match="Parent trial verification did not pass"):
        stf.validate_trial_frameworks(*dirs, out, sys.executable, sys.executable)
    assert not out.exists()


def test_issue9_symlink_and_view_hardening(tmp_path):
    # _input_path rejects symlinked directory and symlinked ancestor.
    real = tmp_path / "real"; real.mkdir()
    link = tmp_path / "link"; link.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match="aliases"):
        stf._input_path(link, True)
    # _pins rejects file symlink and dangling symlink.
    (real / "alias.png").symlink_to(real / "missing.png")
    with pytest.raises(ValueError, match="symlink"):
        stf._pins(real)
    # _contained rejects empty relative and intermediate symlinked ancestor dir.
    trial = spine_fixture(tmp_path)
    (trial / "images").rename(trial / "orig_images")
    (trial / "images").symlink_to(trial / "reference_masks", target_is_directory=True)
    with pytest.raises(ValueError, match="contained regular file"):
        stf._contained(trial, "images/PRIVATE-0.png")
    with pytest.raises(ValueError, match="Unsafe"):
        stf._contained(trial, "")
    # Restore clean fixture and test _view checks.
    sub = tmp_path / "clean"; sub.mkdir()
    trial2 = spine_fixture(sub)
    data = [json.loads(x) for x in (trial2 / "accepted.jsonl").read_text().splitlines()]
    bad_sha = copy.deepcopy(data); bad_sha[0]["image_sha256"] = "f" * 64
    (trial2 / "accepted.jsonl").write_text(jsonl(bad_sha))
    with pytest.raises(ValueError, match="image bytes"):
        stf._view(trial2, sub / "s1", question=data[0]["question"])
    bad_mask = copy.deepcopy(data)
    (trial2 / bad_mask[0]["reference_only"]["reference_mask"]).unlink()
    (trial2 / "accepted.jsonl").write_text(jsonl(data))
    with pytest.raises(ValueError, match="contained regular file"):
        stf._view(trial2, sub / "s2", question=data[0]["question"])
    # Empty mask rejected.
    empty = sub / "empty"; empty.mkdir()
    trial3 = spine_fixture(empty)
    d3 = [json.loads(x) for x in (trial3 / "accepted.jsonl").read_text().splitlines()]
    mpath = trial3 / d3[0]["reference_only"]["reference_mask"]
    Image.new("L", (7, 5), 0).save(mpath)
    d3[0]["reference_only"]["mask_sha256"] = _bytes_sha(mpath.read_bytes())
    (trial3 / "accepted.jsonl").write_text(jsonl(d3))
    with pytest.raises(ValueError, match="nonempty binary PNG"):
        stf._view(trial3, empty / "s3", question=d3[0]["question"])
    # _write rejects NaN.
    with pytest.raises(ValueError):
        stf._write(tmp_path / "nan.json", {"x": float("nan")})


def test_issue9_validate_worker_result_and_main_output_guards(tmp_path, monkeypatch):
    receipt = {"code_files": {"a": "1" * 64}, "processor_files": {"p": "2" * 64}, "accepted": 2}
    rsha = "3" * 64
    good = {
        "version": stf.VERSION, "status": "passed", "framework": "trl",
        "code_files": receipt["code_files"], "processor_files": receipt["processor_files"],
        "worker_inputs_sha256": rsha, "formal_training_rows_created": 0,
        "training_started": False, "model_weights_loaded": False, "multi_image_order_verified": True,
        "negative_controls": {k: True for k in stf.CONTROLS},
        "original": {"samples": 2, "images": 2, "batch_count": 1, "batches": [{}], **{f: True for f in stf.FLAGS}},
    }
    stf._validate_worker_result(good, "trl", receipt, rsha)
    for mutate in (
        lambda r: r.update(training_started=True),
        lambda r: r.update(model_weights_loaded=True),
        lambda r: r.update(formal_training_rows_created=99),
        lambda r: r.update(processor_files={}),
        lambda r: r.update(worker_inputs_sha256="0" * 64),
        lambda r: r.update(version="wrong"),
        lambda r: r["original"].update(samples=0),
        lambda r: r["original"].update(no_truncation=False),
        lambda r: r["original"].update(prompt_mask_verified=False),
        lambda r: r["negative_controls"].pop("multi_image_order_error_rejected"),
        lambda r: r["negative_controls"].clear(),
    ):
        bad = copy.deepcopy(good); mutate(bad)
        with pytest.raises(ValueError, match="complete evaluation preprocessing"):
            stf._validate_worker_result(bad, "trl", receipt, rsha)

    # Worker CLI output path validation.
    d = tmp_path / "cli"; d.mkdir()
    rpath = d / "worker-inputs.json"; rpath.write_text("{}")
    wrong = d / "wrong.json"
    monkeypatch.setattr(sys, "argv", [
        "stf", "--worker", "trl", "--source", str(d), "--reference", str(d), "--trial", str(d),
        "--processor", str(d), "--receipt", str(rpath), "--scratch", str(d), "--output", str(wrong),
    ])
    with pytest.raises(ValueError, match="receipt-neighbour"):
        stf.main()


# ---------------------------------------------------------------------------
# #14: scripts/build_bone_rrg_ct_training.py verify() history replay
# ---------------------------------------------------------------------------

def test_issue14_ct_training_verify_replays_rrg_history(tmp_path, monkeypatch):
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location(
        "build_bone_rrg_ct_training_under_test",
        Path(scripts_dir) / "build_bone_rrg_ct_training.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    datasets = tmp_path / "datasets"; runs = tmp_path / "runs"; runs.mkdir()
    holdout = datasets / "benchmarks/bone-rrg-3d-holdout-v2"; holdout.mkdir(parents=True)
    write_json(holdout / "manifest.json", {"artifacts": {}})
    meta = tmp_path / "meta.csv"; meta.write_text("synthetic")
    publish = tmp_path / "publish"; publish.mkdir()

    # Create 21 synthetic exams: rank 1 occupied by another catalog asset, rank 21 selected.
    exams = [
        {"study_id": f"STU_{i:04d}", "source_patient_group": f"PAT_{i:04d}", "report": "Findings: Normal.\nImpression: Normal.",
         "report_sha256": mod.text_pin("Findings: Normal.\nImpression: Normal."), "source_volumes": []}
        for i in range(21)
    ]
    blocked_exam = exams[0]
    selected_exam = exams[20]
    other_pkg = datasets / "benchmarks/dolchid-rrg-cbct-holdout-v1"; other_pkg.mkdir(parents=True)
    (other_pkg / "test.jsonl").write_text(jsonl([{
        "sample_id": "h1", "patient_id": "CancerVerse:" + blocked_exam["source_patient_group"],
        "exam_id": blocked_exam["study_id"], "split": "test", "image": "images/x.png",
    }]))
    write_json(other_pkg / "manifest.json", {"artifacts": {"images/x.png": {"sha256": "d" * 64}}})
    write_json(datasets / "catalog.json", {"assets": [{"path": "benchmarks/dolchid-rrg-cbct-holdout-v1", "splits": {"test": 1}}]})

    monkeypatch.setattr(mod, "source_pool", lambda *a, **k: ([], set(), set(), set(), {"p": "1"}))
    monkeypatch.setattr(mod, "negative_candidates",
                        lambda _m, _k, deny, held: ([e for e in exams if e["source_patient_group"] not in deny and e["study_id"] not in held][:20], 20))
    monkeypatch.setattr(mod, "evidence", lambda src: (["Normal."], "Normal.", "neg", []))
    monkeypatch.setattr(mod, "isolated", lambda text: ("Normal.", "Normal."))
    monkeypatch.setattr(mod, "phase_order", lambda *a: [])

    rec_path = publish / "receipt.json"; write_json(rec_path, {"study_id": selected_exam["study_id"], "volumes": {}})
    (publish / "train.jsonl").write_text(jsonl([{
        "exam_id": selected_exam["study_id"], "patient_id": "CancerVerse:" + selected_exam["source_patient_group"],
        "findings": "Normal.", "impression": "Normal.", "images": [],
    }]))
    (publish / "labels.jsonl").write_text(jsonl([{
        "exam_id": selected_exam["study_id"], "source_receipt": "receipt.json", "volumes": [],
    }]))
    (publish / "clinical_evidence.jsonl").write_text(jsonl([{
        "exam_id": selected_exam["study_id"], "publisher_report": selected_exam["report"],
        "report_sha256": selected_exam["report_sha256"], "supported_quotes": ["Normal."],
    }]))
    files = {p.relative_to(publish).as_posix(): sha(p) for p in publish.rglob("*") if p.is_file()}
    write_json(publish / "manifest.json", {
        "version": mod.VERSION, "parents": {"p": "1"}, "frozen_holdout_sha256": sha(holdout / "manifest.json"), "files": files,
    })
    write_json(publish.with_suffix(".validation.json"), {"splits": {"train": 1}, "manifest_sha256": sha(publish / "manifest.json")})

    res = mod.verify(publish, datasets, meta, run_root=runs)
    assert res["status"] == "passed" and res["ct_exams_replayed"] == 1

    # Verify denied_hashes from rrg_history.index is also enforced (with matching source_volumes
    # so phase comparison succeeds and the denied-hash check itself triggers).
    selected_exam["source_volumes"] = [{"phase": None}]
    (other_pkg / "test.jsonl").write_text(jsonl([{
        "sample_id": "h1", "patient_id": "CancerVerse:" + blocked_exam["source_patient_group"],
        "exam_id": blocked_exam["study_id"], "split": "test", "image": "images/x.png",
    }]))
    (publish / "vol.nii.gz").write_bytes(b"synthetic-ct-volume-issue14")
    vol_sha = sha(publish / "vol.nii.gz")
    write_json(other_pkg / "manifest.json", {"artifacts": {"images/x.png": {"sha256": vol_sha}}})
    (publish / "train.jsonl").write_text(jsonl([{
        "exam_id": selected_exam["study_id"], "patient_id": "CancerVerse:" + selected_exam["source_patient_group"],
        "findings": "Normal.", "impression": "Normal.", "images": ["vol.nii.gz"],
    }]))
    (publish / "labels.jsonl").write_text(jsonl([{
        "exam_id": selected_exam["study_id"], "source_receipt": "receipt.json",
        "volumes": [{"path": "vol.nii.gz", "sha256": vol_sha, "phase": None}],
    }]))
    files = {p.relative_to(publish).as_posix(): sha(p) for p in publish.rglob("*") if p.is_file() and p.name != "manifest.json"}
    write_json(publish / "manifest.json", {
        "version": mod.VERSION, "parents": {"p": "1"}, "frozen_holdout_sha256": sha(holdout / "manifest.json"), "files": files,
    })
    write_json(publish.with_suffix(".validation.json"), {"splits": {"train": 1}, "manifest_sha256": sha(publish / "manifest.json")})
    with pytest.raises(ValueError, match="denied image hash"):
        mod.verify(publish, datasets, meta, run_root=runs)

    # Replacing only the other package's hash restores a clean pass.
    write_json(other_pkg / "manifest.json", {"artifacts": {"images/x.png": {"sha256": "a" * 64}}})
    res_clean = mod.verify(publish, datasets, meta, run_root=runs)
    assert res_clean["status"] == "passed" and res_clean["ct_exams_replayed"] == 1

    # Verify history drift yields explicit ValueError instead of KeyError.
    write_json(datasets / "catalog.json", {"assets": []})
    with pytest.raises(ValueError, match="missing from replayed candidate pool"):
        mod.verify(publish, datasets, meta, run_root=runs)


# ---------------------------------------------------------------------------
# #15: package_audit._pixel_key full IHDR + fallback
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("color_type", [2, 4, 6])
def test_issue15_pixel_key_handles_non_grayscale_16bit_png(tmp_path, color_type):
    raw = _make_16bit_png_bytes("unused", color_type)
    path = tmp_path / f"ct-{color_type}.png"; path.write_bytes(raw)
    pin = _bytes_sha(raw)
    expected = quality.inspect_image_bytes(raw, pin)["pixel_sha256"]
    assert package_audit._pixel_key(path, pin) == expected
    rec = EvidenceRecord(id=f"c{color_type}", source="synthetic", source_id=f"c{color_type}",
                         url="https://example.invalid", license="cc0-1.0",
                         evidence="a bright round mark is visible.", group_id=f"c{color_type}", split="train",
                         images=[ImageRef(path=str(path), sha256=pin)])
    rec.metadata["image_integrity"] = [quality.inspect_image_bytes(raw, pin)]
    pkg = qa_package(tmp_path / f"pkg-{color_type}", rec)
    audit = package_audit.audit_overlap(pkg, pixels=True)
    assert audit["packages"][0]["splits"]["train"]["distinct_pixels"] == 1


@pytest.mark.parametrize("kind", ["gamma", "srgb", "icc", "trns"])
def test_issue15_pixel_key_falls_back_on_gray16_ancillary_chunks_and_checks_pin(tmp_path, kind):
    kwargs = {}
    if kind == "gamma":
        kwargs["chunk"] = (b"gAMA", struct.pack(">I", 45455))
    elif kind == "srgb":
        kwargs["chunk"] = (b"sRGB", b"\x00")
    elif kind == "icc":
        kwargs["icc_profile"] = b"\x00" * 16
    else:
        kwargs["transparency"] = 0
    raw = _make_gray16_png(1000, **kwargs)
    path = tmp_path / f"gray-{kind}.png"; path.write_bytes(raw)
    pin = _bytes_sha(raw)
    expected = quality.inspect_image_bytes(raw, pin)["pixel_sha256"]
    assert package_audit._pixel_key(path, pin) == expected
    with pytest.raises(ValueError, match="hash mismatch"):
        package_audit._pixel_key(path, "0" * 64)
    rec = EvidenceRecord(id=f"g-{kind}", source="synthetic", source_id=f"g-{kind}",
                         url="https://example.invalid", license="cc0-1.0",
                         evidence="a bright round mark is visible.", group_id=f"g-{kind}", split="train",
                         images=[ImageRef(path=str(path), sha256=pin)])
    rec.metadata["image_integrity"] = [quality.inspect_image_bytes(raw, pin)]
    pkg = qa_package(tmp_path / f"gpkg-{kind}", rec)
    audit = package_audit.audit_overlap(pkg, pixels=True)
    assert audit["packages"][0]["splits"]["train"]["distinct_pixels"] == 1


# ---------------------------------------------------------------------------
# #16: export.verify_export unconditional case schema check
# ---------------------------------------------------------------------------

def test_issue16_schema1_case_package_without_pairing_mode_rejected(tmp_path):
    package = publish_case(tmp_path)
    # Downgrade to schema_version=1 and strip pmc_pairing_mode, audit.jsonl, and task.json.
    for name in ("manifest.json", "report.json"):
        doc = json.loads((package / name).read_text())
        doc["schema_version"] = 1
        doc["metadata"].pop("pmc_pairing_mode", None)
        (package / name).write_text(json.dumps(doc))
    manifest = json.loads((package / "manifest.json").read_text())
    for removed in ("audit.jsonl", "task.json"):
        manifest["artifacts"].pop(removed, None)
        p = package / removed
        if p.exists():
            p.unlink()
    (package / "manifest.json").write_text(json.dumps(manifest))
    rehash_case(package)
    with pytest.raises(ValueError, match="case package requires dataset schema version"):
        export.verify_export(package)


# ---------------------------------------------------------------------------
# Iteration 2 regression tests
# ---------------------------------------------------------------------------

def test_iter2_p1_2_same_split_duplicate_bridge_evicts_and_taints_component():
    selection = {"assignments": []}
    state = {
        "accepted": [],
        "seen_pixels": {"p_a1": "c201"},
        "blocked_pixels": [],
        "seen_documents": {},
        "blocked_documents": [],
    }
    k1, k2, k3, k4 = "doi:10.1234/k1", "doi:10.1234/k2", "doi:10.1234/k3", "doi:10.1234/k4"
    # PMC201 (train) accepted.
    diag._apply_document_gate(state, "PMC201", "train", ["pmcid:PMC201", k1, k2], selection)
    state["accepted"].append({"case_id": "c201", "split": "train", "document_keys": ["pmcid:PMC201", k1, k2],
                              "record": {"metadata": {"pmcid": "PMC201"}}})
    # PMC202 (train) rejected as same-split duplicate; edge (k2, k3) must persist in document_groups.
    with pytest.raises(ValueError, match="duplicate_original_document_group"):
        diag._apply_document_gate(state, "PMC202", "train", ["pmcid:PMC202", k2, k3], selection)
    assert ["doi:10.1234/k2", "doi:10.1234/k3", "pmcid:PMC202"] in state["document_groups"]
    # PMC203 (test) bridges via k3 -> k2 -> PMC201 and must evict PMC201 and taint all keys + pixels.
    with pytest.raises(ValueError, match="discovered_original_doi_cross_split"):
        diag._apply_document_gate(state, "PMC203", "test", ["pmcid:PMC203", k3, k4], selection)
    assert state["accepted"] == []
    expected_blocked = {"pmcid:PMC201", "pmcid:PMC202", "pmcid:PMC203", k1, k2, k3, k4}
    assert expected_blocked <= set(state["blocked_documents"])
    assert "p_a1" in state["blocked_pixels"]
    # Append-only seen_documents preserves original owners.
    assert state["seen_documents"][k2] == {"pmcid": "PMC201", "split": "train"}
    assert state["seen_documents"][k3] == {"pmcid": "PMC202", "split": "train"}
    # PMC204 (train) touching k2 is now blocked_document_cross_partition.
    with pytest.raises(ValueError, match="blocked_document_cross_partition"):
        diag._apply_document_gate(state, "PMC204", "train", ["pmcid:PMC204", k2], selection)
    assert "pmcid:PMC204" in state["blocked_documents"]


def test_iter2_nb1_preflight_only_rejected_extra_keys_are_blocked():
    selection = {"assignments": []}
    state = {"accepted": [], "seen_documents": {}, "blocked_documents": []}
    # PMC101 rejected before acceptance; extra key must still be linked to k1.
    diag._apply_document_gate(state, "PMC101", "train", ["pmcid:PMC101", "doi:10.1/a", "doi:10.1/extra"], selection)
    with pytest.raises(ValueError, match="known_collected_document_cross_partition"):
        diag._apply_document_gate(state, "PMC102", "test", ["pmcid:PMC102", "doi:10.1/a"], selection)
    assert {"pmcid:PMC101", "pmcid:PMC102", "doi:10.1/a", "doi:10.1/extra"} <= set(state["blocked_documents"])
    with pytest.raises(ValueError, match="blocked_document_cross_partition"):
        diag._apply_document_gate(state, "PMC103", "train", ["pmcid:PMC103", "doi:10.1/extra"], selection)


@pytest.mark.parametrize("mode", ["partial_flip", "partial_size", "partial_crc", "partial_missing", "acquired_flip"])
def test_iter2_p2_11_tampered_pre_isolated_ct_fails_closed(tmp_path, monkeypatch, mode):
    same = np.full((5, 7, 3), 512.0, dtype=np.float32)
    ids = [f"bone_{100 + i:05d}_lesion_01" for i in range(10)]
    ids[0] = "bone_90000_lesion_99"
    partial = () if mode == "acquired_flip" else (0,)
    args = make_uls_batch(tmp_path, monkeypatch, ids=ids, arrays={0: same, 3: same}, partial=partial)
    root = args[0]
    pairs_doc = read_json(root / "pairs.json")
    ct_file = root / pairs_doc["pairs"][0]["ct_path"]
    if mode in ("partial_flip", "acquired_flip"):
        raw = bytearray(ct_file.read_bytes())
        raw[-1] ^= 0x01
        ct_file.write_bytes(bytes(raw))
    elif mode == "partial_size":
        ct_file.write_bytes(ct_file.read_bytes() + b"X")
    elif mode == "partial_missing":
        ct_file.unlink()
    elif mode == "partial_crc":
        real_inputs = uls_batch._inputs
        def patched_inputs(*a, **kw):
            res = list(real_inputs(*a, **kw))
            res[3] = copy.deepcopy(res[3])
            res[3][0]["ct_central_metadata"]["crc32"] = "00000000"
            return tuple(res)
        monkeypatch.setattr(uls_batch, "_inputs", patched_inputs)
    with pytest.raises(ValueError, match="Partial|Missing file"):
        uls_batch.build_batch(*args, tmp_path / "pkg")


def _make_diag_selection_and_benchmark(tmp_path: Path, cases: list[dict], *, extra_bench: dict | None = None):
    sel = {
        "version": "bone-trial-candidates-1",
        "previous_development_global_document_keys": [],
        "assignments": [c["assignment"] for c in cases],
    }
    sel_path = tmp_path / "selection.json"
    write_json(sel_path, sel)
    bench = {"purpose": "evaluation_only", "images": [{"sha256": "0" * 64, "pixel_sha256": "1" * 64}]}
    if extra_bench:
        bench.update(extra_bench)
    bench_path = tmp_path / "benchmark.json"
    write_json(bench_path, bench)
    return sel_path, bench_path


def test_iter2_p1_5_legacy_resume_missing_pixel_keys_and_source_isolation_pin(tmp_path, monkeypatch):
    case_a = _build_diag_case(tmp_path, "PMC501", "train")
    case_b = _build_diag_case(tmp_path, "PMC502", "test", colors=((15, 25, 35), (45, 55, 65)))
    sel_path, bench_path = _make_diag_selection_and_benchmark(tmp_path, [case_a, case_b])
    monkeypatch.setattr(diag, "verify_trial_candidates", lambda p: read_json(p))
    monkeypatch.setattr(diag, "preflight_pmc_document", lambda pmcid, *a, **k: {"PMC501": case_a, "PMC502": case_b}[pmcid]["preflight"])
    monkeypatch.setattr(diag, "_pmc_licensed_figures", lambda pmcid, *a, **k: [{"PMC501": case_a, "PMC502": case_b}[pmcid]["record"].model_copy(deep=True)])
    runner = FakeRunner(case_a["response"], case_a["review"], tmp_path / "fake")
    cfg1 = diag.DiagnosisConfig(candidate_manifest=str(sel_path), benchmark_manifest=str(bench_path),
                                target_cases=4, max_documents=2)
    run_dir = tmp_path / "diag-legacy"
    diag.run_bone_diagnosis(cfg1, "synthetic", run_dir, runner_factory=lambda *a: runner)
    inv = read_json(run_dir / "invocation.json")
    assert "source_isolation.py" in inv["implementation"]
    # Strip seen_pixels and blocked_pixels (plus document_groups) and rewind next=1 to hit pixel gate on resume.
    import shutil
    state = diag._load_state(run_dir / "state.json")
    for k in ("seen_pixels", "blocked_pixels", "document_groups"):
        state.pop(k, None)
    state["next"] = 1
    state["stop_reason"] = None
    state["accepted"] = state["accepted"][:1]
    state["outcomes"] = state["outcomes"][:1]
    diag._checkpoint(run_dir / "state.json", state)
    (run_dir / "report.json").unlink()
    shutil.rmtree(run_dir / "dataset")
    rep = diag.run_bone_diagnosis(cfg1, "synthetic", run_dir, resume=True, runner_factory=lambda *a: runner)
    assert rep["accepted_cases"] == 2
    reloaded = diag._load_state(run_dir / "state.json")
    assert [o["pmcid"] for o in reloaded["outcomes"]] == ["PMC501", "PMC502"]
    assert all(o["status"] == "accepted" for o in reloaded["outcomes"])
    assert "seen_pixels" in reloaded and "blocked_pixels" in reloaded and "document_groups" in reloaded


def test_iter2_nb2_expansion_resume_merges_parent_blocklists(tmp_path, monkeypatch):
    case_p = _build_diag_case(tmp_path, "PMC601", "train")
    case_c = _build_diag_case(tmp_path, "PMC602", "test", colors=((5, 15, 25), (35, 45, 55)))
    sel_path, bench_path = _make_diag_selection_and_benchmark(tmp_path, [case_p, case_c])
    monkeypatch.setattr(diag, "verify_trial_candidates", lambda p: read_json(p))
    monkeypatch.setattr(exp, "verify_trial_candidates", lambda p: read_json(p))
    parent = tmp_path / "parent"
    diag_cfg = diag.DiagnosisConfig(candidate_manifest=str(sel_path), benchmark_manifest=str(bench_path),
                                    target_cases=2, max_documents=1)
    monkeypatch.setattr(diag, "preflight_pmc_document", lambda *a, **k: case_p["preflight"] | {"status": "rejected", "reasons": [{"reason": "x"}]})
    diag.run_bone_diagnosis(diag_cfg, "synthetic", parent, runner_factory=lambda *a: FakeRunner([]))
    # Inject parent blocklists into parent state and re-hash invocation reference inside child.
    pstate = diag._load_state(parent / "state.json")
    pstate["blocked_pixels"] = ["b" * 64]
    pstate["blocked_documents"] = ["doi:10.9/parent-blocked"]
    pstate["document_groups"] = [["doi:10.9/parent-blocked", "doi:10.9/parent-linked"]]
    diag._checkpoint(parent / "state.json", pstate)

    exp_cfg = exp.ExpansionConfig(continue_from=str(parent), candidate_manifest=str(sel_path),
                                  benchmark_manifest=str(bench_path), target_cases=2, max_documents=2)
    monkeypatch.setattr(exp, "preflight_pmc_document", lambda *a, **k: case_c["preflight"] | {"status": "rejected", "reasons": [{"reason": "y"}]})
    child = tmp_path / "child"
    exp.expand_bone_diagnosis(exp_cfg, "synthetic", child, runner_factory=lambda *a: FakeRunner([]))
    inv = read_json(child / "invocation.json")
    assert "source_isolation.py" in inv["implementation"]
    # Simulate an in-flight child checkpoint lacking inherited blocklists and verify resume merges them.
    cstate = diag._load_state(child / "state.json")
    cstate["blocked_pixels"] = []
    cstate["blocked_documents"] = []
    cstate["document_groups"] = []
    diag._checkpoint(child / "state.json", cstate)
    (child / "report.json").unlink()
    exp.expand_bone_diagnosis(exp_cfg, "synthetic", child, resume=True, runner_factory=lambda *a: FakeRunner([]))
    merged = diag._load_state(child / "state.json")
    assert "b" * 64 in merged["blocked_pixels"]
    assert {"doi:10.9/parent-blocked", "doi:10.9/parent-linked"} <= set(merged["blocked_documents"])

    # Retained accepted case colliding with inherited blocked_documents fails closed on resume.
    cstate = diag._load_state(child / "state.json")
    cstate["accepted"] = [{"case_id": "bad", "split": "train", "document_keys": ["doi:10.9/parent-linked"],
                           "record": {"metadata": {"pmcid": "PMC699"}, "images": []}}]
    cstate["blocked_documents"] = []
    cstate["document_groups"] = []
    diag._checkpoint(child / "state.json", cstate)
    (child / "report.json").unlink()
    with pytest.raises(ValueError, match="Parent original document cross-partition conflict"):
        exp.expand_bone_diagnosis(exp_cfg, "synthetic", child, resume=True, runner_factory=lambda *a: FakeRunner([]))


def test_iter2_p1_7_uppercase_hex_and_none_provenance(tmp_path):
    from finetune_data_lab import source_isolation
    from finetune_data_lab.models import Settings
    img = tmp_path / "img.png"
    Image.new("RGB", (8, 8), (12, 34, 56)).save(img)
    file_sha = sha(img)
    undec_sha = "abcdef0123456789" * 4
    rec_upper = EvidenceRecord(
        id="u1", source="synthetic", source_id="u1", url="https://example.invalid", license="cc0-1.0",
        evidence="Synthetic", group_id="g1", images=[ImageRef(path=str(img), sha256=file_sha)],
        metadata={"image_provenance": [{"original_sha256": undec_sha.upper()}]},
    )
    assert diag._record_bytes_overlap(rec_upper, {undec_sha}) is True
    rec_none = rec_upper.model_copy(deep=True)
    rec_none.metadata["image_provenance"] = None
    assert diag._record_bytes_overlap(rec_none, {undec_sha}) is False
    kept, excluded, conflicts, _ = source_isolation.partition_sources(
        [rec_upper], [rec_upper], Settings(), None, {undec_sha},
    )
    assert kept == [] and len(excluded) == 1 and not conflicts


def test_iter2_p1_11_legacy_parent_pixel_collision_closes_secondary_pixels_and_docs(tmp_path):
    parent = tmp_path / "parent"
    for sub in ("preflights", "collected"):
        (parent / sub).mkdir(parents=True)
    p_shared = tmp_path / "shared.png"; Image.new("RGB", (8, 8), (10, 10, 10)).save(p_shared)
    p_a2 = tmp_path / "a2.png"; Image.new("RGB", (8, 8), (20, 20, 20)).save(p_a2)
    p_b2 = tmp_path / "b2.png"; Image.new("RGB", (8, 8), (30, 30, 30)).save(p_b2)
    sh_pix = quality.inspect_image(p_shared)["pixel_sha256"]
    a2_pix = quality.inspect_image(p_a2)["pixel_sha256"]
    b2_pix = quality.inspect_image(p_b2)["pixel_sha256"]
    write_json(parent / "preflights/PMC951.json", {
        "pmcid": "PMC951", "metadata": {"doi": "10.1234/a951"}, "original_attribution": {"dois": []},
    })
    write_json(parent / "preflights/PMC952.json", {
        "pmcid": "PMC952", "metadata": {"doi": "10.1234/b952"}, "original_attribution": {"dois": []},
    })
    write_json(parent / "collected/PMC951.json", {"records": [{"images": [
        {"path": str(p_shared), "sha256": sha(p_shared)},
        {"path": str(p_a2), "sha256": sha(p_a2)},
    ]}]})
    write_json(parent / "collected/PMC952.json", {"records": [{"images": [
        {"path": str(p_shared), "sha256": sha(p_shared)},
        {"path": str(p_b2), "sha256": sha(p_b2)},
    ]}]})
    diag._checkpoint(parent / "state.json", {
        "accepted": [],
        "outcomes": [
            {"pmcid": "PMC951", "split": "train", "status": "rejected"},
            {"pmcid": "PMC952", "split": "test", "status": "rejected"},
        ],
    })
    _, _, _, blocked_pixels, blocked_documents = exp.prior_state([parent])
    assert {sh_pix, a2_pix, b2_pix} <= set(blocked_pixels)
    assert {"pmcid:PMC951", "pmcid:PMC952", "doi:10.1234/a951", "doi:10.1234/b952"} <= set(blocked_documents)


def test_iter2_p3_1_record_images_whitespace_and_bare_string():
    assert rrg_history.record_images({"image": "   "}) == []
    assert rrg_history.record_images({"image": "   ", "input": {"image": "b.png"}}) == ["b.png"]
    assert rrg_history.record_images({"input": {"image": "   "}}) == []
    assert rrg_history.record_images({"images": "abc.png"}) == ["abc.png"]
    assert rrg_history.record_images({"images": "  abc.png  "}) == ["abc.png"]
    assert rrg_history.record_images({"images": "   "}) == []
    assert rrg_history.record_images({"images": ["   "], "image": "b.png"}) == ["b.png"]
    assert rrg_history.record_images({"images": [None, 123], "image": "b.png"}) == ["b.png"]
    assert rrg_history.record_images({"images": ["a.png"], "image": "b.png"}) == ["a.png", "b.png"]
    assert rrg_history.record_images({"images": ["a.png"], "input": {"image": "b.png"}}) == ["a.png", "b.png"]
    assert rrg_history.record_images({"images": [" a.png ", "a.png"], "image": "a.png"}) == ["a.png"]
    assert rrg_history.record_images({"image": "  a.png  "}) == ["a.png"]
    assert rrg_history.record_images({"images": 123}) == []
    assert rrg_history.record_images({"images": ("a.png", "b.png")}) == ["a.png", "b.png"]


@pytest.mark.parametrize("bad_integrity", [None, "bad"])
def test_iter2_p2_2_non_dict_integrity_does_not_crash(tmp_path, monkeypatch, bad_integrity):
    import test_localization_pipeline as loc_fixtures
    from finetune_data_lab import detection_pipeline, supervision_audit
    _, index = loc_fixtures.material(tmp_path, monkeypatch)
    # curated_source._validate_source_row rejects non-dict integrity with ValueError (not AttributeError).
    with pytest.raises(ValueError, match="Original image locator/digest mismatch"):
        curated_source._validate_source_row(
            {"original_labels": {"image_id": "x.png", "tumor": "0"}, "image_id": "x.png",
             "source_id": "figshare:27865398:v1:x.png", "table_row": 2, "table_path": "dataset.xlsx",
             "table_sheet": "sheet1", "table_archive_member": curated_source.btxrd.TABLE_MEMBER,
             "source_group": curated_source.btxrd.GROUP_ID, "patient_id": None, "split": None,
             "source_url": curated_source.btxrd.PUBLIC_URL, "license": "cc-by-4.0",
             "source_class": None, "image": {"integrity": bad_integrity}},
            {"image_id": "x.png", "tumor": "0"}, 2, {},
        )
    # localization_export.verify_localization_export hits _row_overlaps_eval cleanly without AttributeError.
    clean_bench = {"purpose": "evaluation_only", "images": [{"sha256": "f" * 64, "pixel_sha256": "e" * 64}]}
    clean_bench_path = tmp_path / "clean-bench.json"; write_json(clean_bench_path, clean_bench)
    loc_res = localization.build_localization_dataset(index, tmp_path / "loc-run", target=1,
                                                      benchmark_manifest=clean_bench_path)
    loc_pkg = Path(loc_res["dataset"])
    real_keyed = curated_source._keyed
    def patched_keyed(rows):
        mapping = real_keyed(rows)
        if any(isinstance(r, dict) and "image_id" in r and "source_quality" not in r for r in rows):
            mapping["extra-bad-integrity"] = {"source_id": "extra-bad-integrity", "image": {"integrity": bad_integrity}}
        return mapping
    with monkeypatch.context() as m:
        m.setattr(curated_source, "_keyed", patched_keyed)
        # Reaches line 173 pixel_members loop (no AttributeError); fails cleanly at table coverage check.
        with pytest.raises(ValueError, match="Portable source table/annotation coverage mismatch"):
            localization_export.verify_localization_export(loc_pkg)

    # Also exercise localization_export._row_overlaps_eval (line 265) directly by mutating
    # an originals entry immediately before line 265 runs.
    captured_originals = []
    def capturing_keyed(rows):
        mapping = real_keyed(rows)
        if any(isinstance(r, dict) and "image_id" in r and "source_quality" not in r for r in rows):
            captured_originals.append(mapping)
        return mapping
    real_excl = quality.exclude_benchmark_groups
    hit_row_overlap = []
    def mutating_excl(records, bench):
        hit_row_overlap.append(True)
        target_row = next(iter(captured_originals[-1].values()))
        target_row["image"] = {"integrity": bad_integrity}
        return real_excl(records, bench)
    with monkeypatch.context() as m:
        m.setattr(curated_source, "_keyed", capturing_keyed)
        m.setattr(quality, "exclude_benchmark_groups", mutating_excl)
        assert localization_export.verify_localization_export(loc_pkg)["valid"] is True
        assert hit_row_overlap == [True]

    # detection_export._rederive hits _row_overlaps_eval cleanly without AttributeError.
    audit_dir = tmp_path / "absence-audit"
    supervision_audit.audit_supervision(index, audit_dir)
    loc_res2 = localization.build_localization_dataset(index, tmp_path / "loc-run2", target=1)
    det_res = detection_pipeline.build_detection_dataset(
        Path(loc_res2["dataset"]), index, tmp_path / "det-run", absence_audit=audit_dir,
        positive_target=1, negative_target=1,
    )
    det_pkg = Path(det_res["dataset"])
    rep_det = read_json(det_pkg / "report.json")
    rep_det["metadata"]["benchmark_manifest"] = clean_bench
    rep_det["metadata"]["execution_request"]["benchmark_manifest_sha256"] = digest(clean_bench)
    rep_det["metadata"]["config_fingerprint"] = digest(rep_det["metadata"]["execution_request"])
    write_json(det_pkg / "report.json", rep_det)
    man_det = read_json(det_pkg / "manifest.json")
    man_det["metadata"] = rep_det["metadata"]
    man_det["artifacts"]["report.json"] = sha(det_pkg / "report.json")
    write_json(det_pkg / "manifest.json", man_det)
    real_ctx = detection_export._source_context
    def patched_ctx(*a, **kw):
        src_manifest, originals = real_ctx(*a, **kw)
        return src_manifest, [*originals, {"source_id": "extra-bad", "image": {"integrity": bad_integrity},
                                           "original_labels": {"tumor": "0"}, "source_quality": {"status": "quarantined"}}]
    with monkeypatch.context() as m:
        m.setattr(detection_export, "_source_context", patched_ctx)
        # Reaches line 242 benchmark check (no AttributeError); fails cleanly at selection/coverage check.
        with pytest.raises(ValueError):
            detection_export._rederive(det_pkg, rep_det["metadata"])


def test_iter2_p3_4b_case_linkage_none_raises_value_error(tmp_path):
    package = publish_case(tmp_path)
    src_lines = [json.loads(line) for line in (package / "sources.jsonl").read_text().splitlines() if line.strip()]
    src_lines[0]["metadata"]["case_linkage"] = None
    (package / "sources.jsonl").write_text(jsonl(src_lines))
    for name in ("manifest.json", "report.json"):
        doc = json.loads((package / name).read_text())
        doc["schema_version"] = 1
        doc["metadata"].pop("pmc_pairing_mode", None)
        (package / name).write_text(json.dumps(doc))
    manifest = json.loads((package / "manifest.json").read_text())
    for removed in ("audit.jsonl", "task.json"):
        manifest["artifacts"].pop(removed, None)
        p = package / removed
        if p.exists():
            p.unlink()
    (package / "manifest.json").write_text(json.dumps(manifest))
    rehash_case(package)
    with pytest.raises(ValueError, match="case package requires dataset schema version"):
        export.verify_export(package)


@pytest.mark.parametrize("text", [
    "Exampleoma was confirmed; probable Exampleoma, WHO grade II.",
    "Exampleoma was confirmed; likely Exampleoma, WHO grade II.",
    "Exampleoma, WHO grade II, and probable.",
    "Exampleoma, WHO grade II, but probably not.",
    "Probable Exampleoma, and its WHO grade II was uncertain.",
    "Favored Exampleoma, whose WHO grade II was uncertain.",
    "Suspected Exampleoma, and its WHO grade II was uncertain.",
    "The lesion was probable Exampleoma, and its WHO grade II was uncertain.",
    "The tumor favored Exampleoma, and its WHO grade II was uncertain.",
    "The lesion was favored as Exampleoma, and its WHO grade II was uncertain.",
    "Exampleoma, which was favored, and its WHO grade II was uncertain.",
    "Exampleoma, probably, and its WHO grade II was uncertain.",
    "Exampleoma was confirmed, and the target remains probable, and its WHO grade II was uncertain.",
    "Exampleoma was confirmed, and it remains probable, and its WHO grade II was uncertain.",
    "Exampleoma was confirmed, yet it was favored, and its WHO grade II was uncertain.",
])
def test_iter2_issue8_f5_to_f8_block_entity_exemption(text):
    record, raw, value = entity_value(attribute_text=text)
    result = cohort_receipt(record, raw, value)
    assert result["decision"]["attribute_decisions"][0]["status"] == "blocking"
    assert cohort.cohort_decision(result) == "uncertain"


@pytest.mark.parametrize("text", [
    "The Exampleoma was confirmed, and WHO grade II remained indeterminate after ancillary histopathological reassessment.",
    "Exampleoma was confirmed, and its WHO grade II was uncertain.",
    "WHO grade II of Exampleoma was indeterminate.",
    "WHO grade II of Exampleoma was uncertain.",
    "Exampleoma was confirmed, and WHO grade II was probable.",
    "Exampleoma, WHO grade II.",
    "The Exampleoma was confirmed, and WHO grade II remained equivocal.",
])
def test_iter2_issue8_clean_positive_controls_remain_eligible(text):
    record, raw, value = entity_value(attribute_text=text)
    result = cohort_receipt(record, raw, value)
    assert cohort.cohort_decision(result) == "eligible"
    assert result["decision"]["attribute_decisions"][0]["status"] == "ancillary_supported"


def test_iter2_issue9_f1_to_f4_spine_trial_framework_hardening(tmp_path, monkeypatch):
    # F1 & F2: non-dict worker results and bool/float formal_training_rows_created raise ValueError.
    receipt = {"code_files": {"a": "1" * 64}, "processor_files": {"p": "2" * 64}, "accepted": 2}
    rsha = "3" * 64
    for bad_result in ([], None, "passed", 1):
        with pytest.raises(ValueError, match="complete evaluation preprocessing"):
            stf._validate_worker_result(bad_result, "trl", receipt, rsha)
    good = {
        "version": stf.VERSION, "status": "passed", "framework": "trl",
        "code_files": receipt["code_files"], "processor_files": receipt["processor_files"],
        "worker_inputs_sha256": rsha, "formal_training_rows_created": 0,
        "training_started": False, "model_weights_loaded": False, "multi_image_order_verified": True,
        "negative_controls": {k: True for k in stf.CONTROLS},
        "original": {"samples": 2, "images": 2, "batch_count": 1, "batches": [{}], **{f: True for f in stf.FLAGS}},
    }
    for bad_rows in (False, 0.0):
        bad = copy.deepcopy(good)
        bad["formal_training_rows_created"] = bad_rows
        with pytest.raises(ValueError, match="complete evaluation preprocessing"):
            stf._validate_worker_result(bad, "trl", receipt, rsha)

    # F3: _view deduplicates resolved image paths (images/./... and images//...).
    for alias in ("images/./clean-0.png", "images//clean-0.png"):
        sub = tmp_path / ("alias-" + alias.replace("/", "_").replace(".", "d"))
        sub.mkdir()
        trial = spine_fixture(sub)
        acc = [json.loads(line) for line in (trial / "accepted.jsonl").read_text().splitlines() if line.strip()]
        trl = [json.loads(line) for line in (trial / "trl/eval.jsonl").read_text().splitlines() if line.strip()]
        lf = [json.loads(line) for line in (trial / "llamafactory/eval.jsonl").read_text().splitlines() if line.strip()]
        acc[1]["images"] = [alias]
        acc[1]["image_sha256"] = acc[0]["image_sha256"]
        trl[1]["images"] = [alias]
        lf[1]["images"] = [alias]
        (trial / "accepted.jsonl").write_text(jsonl(acc))
        (trial / "trl/eval.jsonl").write_text(jsonl(trl))
        (trial / "llamafactory/eval.jsonl").write_text(jsonl(lf))
        with pytest.raises(ValueError, match="one-image evaluation"):
            stf._view(trial, sub / "scratch", question=acc[0]["question"])

    # F4: _worker rejects scratch=out/../out and batch_size=True.
    out = tmp_path / "out"; out.mkdir()
    rpath = out / "worker-inputs.json"
    write_json(rpath, {
        "version": stf.VERSION, "purpose": "evaluation_only", "batch_size": 1,
        "source_directory": str(out), "reference_directory": str(out),
        "trial_directory": str(out), "processor_directory": str(out),
    })
    with pytest.raises(ValueError, match="purpose/version/batch"):
        stf._worker("trl", out, out, out, out, rpath, out / "child", True)
    with pytest.raises(ValueError, match="isolated output child"):
        stf._worker("trl", out, out, out, out, rpath, out / ".." / out.name, 1)

    # F4: main() --worker rejects symlinked --receipt and --timeout nan.
    sym_receipt = out / "sym-worker-inputs.json"
    sym_receipt.symlink_to(rpath)
    monkeypatch.setattr(sys, "argv", [
        "stf", "--worker", "trl", "--source", str(out), "--reference", str(out), "--trial", str(out),
        "--processor", str(out), "--receipt", str(sym_receipt), "--scratch", str(out),
        "--output", str(out / "trl.json"), "--timeout", "10",
    ])
    with pytest.raises(ValueError, match="symlink"):
        stf.main()
    monkeypatch.setattr(sys, "argv", [
        "stf", "--worker", "trl", "--source", str(out), "--reference", str(out), "--trial", str(out),
        "--processor", str(out), "--receipt", str(rpath), "--scratch", str(out),
        "--output", str(out / "trl.json"), "--timeout", "nan",
    ])
    with pytest.raises(ValueError, match="Invalid framework limits"):
        stf.main()

    # Positive control: venv python symlink is preserved by _python_executable.
    venv_py = tmp_path / "venv-python"
    venv_py.symlink_to(sys.executable)
    assert stf._python_executable(venv_py) == str(venv_py)


# ---------------------------------------------------------------------------
# Iteration 3 regression tests (R1-R7, N1-N6)
# ---------------------------------------------------------------------------

def test_iter3_r1_preflight_only_bridge_closes_inrun_for_diagnosis_and_expansion(tmp_path, monkeypatch):
    # Case 1: bone_diagnosis in-run: A(train,{k1,k2}) -> B(train,{k2,k3}, preflight_rejected) -> C(test,{k3,k4}).
    sub1 = tmp_path / "diag"
    sub1.mkdir()
    ca = _build_diag_case(sub1, "PMC241", "train", doi="10.1234/k1", extra_dois=["10.1234/k2"],
                          colors=((10, 20, 30), (11, 20, 30)))
    cb = _build_diag_case(sub1, "PMC242", "train", doi="10.1234/k2", extra_dois=["10.1234/k3"],
                          colors=((20, 30, 40), (21, 30, 40)))
    cb["preflight"]["status"] = "preflight_rejected"
    cb["preflight"]["reasons"] = [{"reason": "license_excluded"}]
    cc = _build_diag_case(sub1, "PMC243", "test", doi="10.1234/k3", extra_dois=["10.1234/k4"],
                          colors=((30, 40, 50), (31, 40, 50)))
    cases = {c["pmcid"]: c for c in (ca, cb, cc)}
    sel_path, bench_path = _make_diag_selection_and_benchmark(sub1, [ca, cb, cc])
    monkeypatch.setattr(diag, "verify_trial_candidates", lambda p: read_json(p))
    monkeypatch.setattr(diag, "freeze_queue", lambda *a: [ca["assignment"], cb["assignment"], cc["assignment"]])
    monkeypatch.setattr(diag, "preflight_pmc_document", lambda pmcid, *a, cs=cases, **k: cs[pmcid]["preflight"])
    monkeypatch.setattr(diag, "_pmc_licensed_figures", lambda pmcid, *a, cs=cases, **k: [cs[pmcid]["record"].model_copy(deep=True)])
    diag_run = sub1 / "run"
    rep = diag.run_bone_diagnosis(
        diag.DiagnosisConfig(candidate_manifest=str(sel_path), benchmark_manifest=str(bench_path),
                             target_cases=4, max_documents=3),
        "synthetic", diag_run, runner_factory=lambda *a: FakeRunner(ca["response"], ca["review"], sub1 / "fake"),
    )
    assert rep["accepted_cases"] == 0
    state = diag._load_state(diag_run / "state.json")
    assert {"doi:10.1234/k1", "doi:10.1234/k2", "doi:10.1234/k3", "doi:10.1234/k4",
            "pmcid:PMC241", "pmcid:PMC242", "pmcid:PMC243"} <= set(state["blocked_documents"])
    assert ["doi:10.1234/k2", "doi:10.1234/k3", "pmcid:PMC242"] in state["document_groups"]
    outcomes = {o["pmcid"]: o for o in state["outcomes"]}
    assert outcomes["PMC242"]["reason"] == "preflight:license_excluded"
    # Downstream prior_state must stay consistent and not fail closed on a poisoned parent.
    assert exp.prior_state([diag_run])[0] == []

    # Case 2: expand_bone_diagnosis in-run with preflight-only bridge B.
    sub2 = tmp_path / "exp"
    sub2.mkdir()
    p0 = _build_diag_case(sub2, "PMC700", "train", colors=((5, 5, 5), (6, 6, 6)))
    e1 = _build_diag_case(sub2, "PMC701", "train", doi="10.1234/e1", extra_dois=["10.1234/e2"],
                          colors=((15, 25, 35), (16, 25, 35)), use_diag_source=True)
    e2 = _build_diag_case(sub2, "PMC702", "train", doi="10.1234/e2", extra_dois=["10.1234/e3"],
                          colors=((25, 35, 45), (26, 35, 45)), use_diag_source=True)
    e2["preflight"]["status"] = "preflight_rejected"
    e2["preflight"]["reasons"] = [{"reason": "license_excluded"}]
    e3 = _build_diag_case(sub2, "PMC703", "test", doi="10.1234/e3", extra_dois=["10.1234/e4"],
                          colors=((35, 45, 55), (36, 45, 55)), use_diag_source=True)
    all2 = {c["pmcid"]: c for c in (p0, e1, e2, e3)}
    sel2, bench2 = _make_diag_selection_and_benchmark(sub2, [p0, e1, e2, e3])
    monkeypatch.setattr(diag, "freeze_queue", lambda *a: [p0["assignment"]])
    monkeypatch.setattr(diag, "preflight_pmc_document", lambda pmcid, *a, cs=all2, **k: cs[pmcid]["preflight"])
    monkeypatch.setattr(diag, "_pmc_licensed_figures", lambda pmcid, *a, cs=all2, **k: [cs[pmcid]["record"].model_copy(deep=True)])
    parent2 = sub2 / "parent"
    diag.run_bone_diagnosis(
        diag.DiagnosisConfig(candidate_manifest=str(sel2), benchmark_manifest=str(bench2),
                             target_cases=4, max_documents=1),
        "synthetic", parent2, runner_factory=lambda *a: FakeRunner(p0["response"], p0["review"], sub2 / "pf"),
    )
    monkeypatch.setattr(exp, "verify_trial_candidates", lambda p: read_json(p))
    monkeypatch.setattr(exp, "continuation_queue", lambda *a: [e1["assignment"], e2["assignment"], e3["assignment"]])
    monkeypatch.setattr(exp, "preflight_pmc_document", lambda pmcid, *a, cs=all2, **k: cs[pmcid]["preflight"])
    monkeypatch.setattr(exp, "_collect", lambda pf, *a, cs=all2, **k: [cs[pf["pmcid"]]["record"].model_copy(deep=True)])
    child2 = sub2 / "child"
    rep2 = exp.expand_bone_diagnosis(
        exp.ExpansionConfig(continue_from=str(parent2), candidate_manifest=str(sel2),
                            benchmark_manifest=str(bench2), target_cases=6, max_documents=3),
        "synthetic", child2, runner_factory=lambda *a: FakeRunner(e1["response"], e1["review"], sub2 / "cf"),
    )
    assert rep2["accepted_cases"] == 1
    cstate = diag._load_state(child2 / "state.json")
    assert [c["record"]["metadata"]["pmcid"] for c in cstate["accepted"]] == ["PMC700"]
    assert {"doi:10.1234/e1", "doi:10.1234/e2", "doi:10.1234/e3", "doi:10.1234/e4",
            "pmcid:PMC701", "pmcid:PMC702", "pmcid:PMC703"} <= set(cstate["blocked_documents"])
    assert [c["record"]["metadata"]["pmcid"] for c in exp.prior_state([child2])[0]] == ["PMC700"]

    # Case 3: preflight-only B itself closes a conflict between already-accepted A(train) and C(test).
    sub3 = tmp_path / "diag-b-closes"
    sub3.mkdir()
    a3 = _build_diag_case(sub3, "PMC841", "train", doi="10.1234/x1", extra_dois=["10.1234/x2"],
                          colors=((12, 22, 32), (13, 22, 32)))
    c3 = _build_diag_case(sub3, "PMC843", "test", doi="10.1234/x3", extra_dois=["10.1234/x4"],
                          colors=((32, 42, 52), (33, 42, 52)))
    b3 = _build_diag_case(sub3, "PMC842", "train", doi="10.1234/x2", extra_dois=["10.1234/x3"],
                          colors=((22, 32, 42), (23, 32, 42)))
    b3["preflight"]["status"] = "preflight_rejected"
    b3["preflight"]["reasons"] = [{"reason": "license_excluded"}]
    cases3 = {c["pmcid"]: c for c in (a3, c3, b3)}
    sel3, bench3 = _make_diag_selection_and_benchmark(sub3, [a3, c3, b3])
    monkeypatch.setattr(diag, "freeze_queue", lambda *a: [a3["assignment"], c3["assignment"], b3["assignment"]])
    monkeypatch.setattr(diag, "preflight_pmc_document", lambda pmcid, *a, cs=cases3, **k: cs[pmcid]["preflight"])
    monkeypatch.setattr(diag, "_pmc_licensed_figures", lambda pmcid, *a, cs=cases3, **k: [cs[pmcid]["record"].model_copy(deep=True)])
    run3 = sub3 / "run"
    rep3 = diag.run_bone_diagnosis(
        diag.DiagnosisConfig(candidate_manifest=str(sel3), benchmark_manifest=str(bench3),
                             target_cases=4, max_documents=3),
        "synthetic", run3, runner_factory=lambda *a: FakeRunner(a3["response"], a3["review"], sub3 / "fake"),
    )
    assert rep3["accepted_cases"] == 0
    s3 = diag._load_state(run3 / "state.json")
    assert {"doi:10.1234/x1", "doi:10.1234/x2", "doi:10.1234/x3", "doi:10.1234/x4",
            "pmcid:PMC841", "pmcid:PMC842", "pmcid:PMC843"} <= set(s3["blocked_documents"])
    assert exp.prior_state([run3])[0] == []


def test_iter3_r4_expansion_resume_checks_child_seen_documents(tmp_path, monkeypatch):
    case_p = _build_diag_case(tmp_path, "PMC301", "train")
    case_c = _build_diag_case(tmp_path, "PMC306", "validation", doi="10.1234/ok2",
                              colors=((5, 15, 25), (35, 45, 55)), use_diag_source=True)
    sel_path, bench_path = _make_diag_selection_and_benchmark(tmp_path, [case_p, case_c])
    monkeypatch.setattr(diag, "verify_trial_candidates", lambda p: read_json(p))
    monkeypatch.setattr(exp, "verify_trial_candidates", lambda p: read_json(p))
    monkeypatch.setattr(diag, "preflight_pmc_document", lambda *a, **k: case_p["preflight"] | {"status": "rejected", "reasons": [{"reason": "x"}]})
    parent = tmp_path / "parent"
    diag.run_bone_diagnosis(
        diag.DiagnosisConfig(candidate_manifest=str(sel_path), benchmark_manifest=str(bench_path),
                             target_cases=2, max_documents=1),
        "synthetic", parent, runner_factory=lambda *a: FakeRunner(case_p["response"], case_p["review"], tmp_path / "pf"),
    )
    exp_cfg = exp.ExpansionConfig(continue_from=str(parent), candidate_manifest=str(sel_path),
                                  benchmark_manifest=str(bench_path), target_cases=4, max_documents=1)
    monkeypatch.setattr(exp, "continuation_queue", lambda *a: [case_c["assignment"]])
    monkeypatch.setattr(exp, "preflight_pmc_document", lambda *a, **k: case_c["preflight"])
    monkeypatch.setattr(exp, "_collect", lambda *a, **k: [case_c["record"].model_copy(deep=True)])
    child = tmp_path / "child"
    exp.expand_bone_diagnosis(exp_cfg, "synthetic", child,
                              runner_factory=lambda *a: FakeRunner(case_c["response"], case_c["review"], tmp_path / "cf"))
    # Pre-patch child state missing blocklists/document_groups with a child-local seen_documents split conflict.
    cstate = diag._load_state(child / "state.json")
    assert len(cstate["accepted"]) == 1
    cstate.pop("blocked_documents", None)
    cstate.pop("document_groups", None)
    cstate["seen_documents"]["doi:10.1234/ok2"] = {"pmcid": "PMC999", "split": "test"}
    diag._checkpoint(child / "state.json", cstate)
    (child / "report.json").unlink()
    with pytest.raises(ValueError, match="Parent original document cross-partition conflict"):
        exp.expand_bone_diagnosis(exp_cfg, "synthetic", child, resume=True,
                                  runner_factory=lambda *a: FakeRunner(case_c["response"], case_c["review"], tmp_path / "cf"))


def test_iter3_r7_tuple_provenance_whitespace_and_legacy_pixel_eviction_closure(tmp_path, monkeypatch):
    from finetune_data_lab import source_isolation
    from finetune_data_lab.models import Settings
    img = tmp_path / "img.png"
    Image.new("RGB", (8, 8), (12, 34, 56)).save(img)
    file_sha = sha(img)
    undec_sha = "abcdef0123456789" * 4
    img_ref = ImageRef.model_construct(path=str(img), sha256=f" {file_sha.upper()} ")
    rec_tuple = EvidenceRecord.model_construct(
        id="t1", source="synthetic", source_id="t1", url="https://example.invalid", license="cc0-1.0",
        evidence="Synthetic", group_id="g1", images=[img_ref],
        metadata={"image_provenance": ({"original_sha256": f"  {undec_sha.upper()}  "},)},
        split=None, patient_id=None,
    )
    assert diag._record_bytes_overlap(rec_tuple, {undec_sha}) is True
    assert diag._record_bytes_overlap(rec_tuple, {file_sha}) is True
    rec_part = EvidenceRecord(
        id="t2", source="synthetic", source_id="t2", url="https://example.invalid", license="cc0-1.0",
        evidence="Synthetic", group_id="g2", images=[ImageRef(path=str(img), sha256=file_sha)],
        metadata={"image_provenance": ({"original_sha256": f"  {undec_sha.upper()}  "},)},
    )
    kept, excluded, conflicts, _ = source_isolation.partition_sources(
        [rec_part], [rec_part], Settings(), None, {undec_sha},
    )
    assert kept == [] and len(excluded) == 1 and not conflicts
    rec_part_img = rec_part.model_copy(deep=True)
    rec_part_img.metadata["image_provenance"] = ()
    kept2, excluded2, conflicts2, _ = source_isolation.partition_sources(
        [rec_part_img], [rec_part_img], Settings(), None, {f" {file_sha.upper()} "},
    )
    assert kept2 == [] and len(excluded2) == 1 and not conflicts2

    # Legacy checkpoint missing document_groups: pixel-collision eviction closes preflight + seen_documents links.
    sub = tmp_path / "legacy-evict"
    sub.mkdir()
    c1 = _build_diag_case(sub, "PMC601", "train", doi="10.1234/k1", extra_dois=["10.1234/k2"],
                          colors=((10, 20, 30), (11, 20, 30)))
    c2 = _build_diag_case(sub, "PMC602", "train", doi="10.1234/k2", extra_dois=["10.1234/k3"],
                          colors=((20, 30, 40), (21, 30, 40)))
    c3 = _build_diag_case(sub, "PMC603", "test", doi="10.1234/k4",
                          colors=((10, 20, 30), (31, 40, 50)))
    cases = {c["pmcid"]: c for c in (c1, c2, c3)}
    sel_path, bench_path = _make_diag_selection_and_benchmark(sub, [c1, c2, c3])
    monkeypatch.setattr(diag, "verify_trial_candidates", lambda p: read_json(p))
    monkeypatch.setattr(diag, "freeze_queue", lambda *a: [c1["assignment"], c2["assignment"]])
    monkeypatch.setattr(diag, "preflight_pmc_document", lambda pmcid, *a, cs=cases, **k: cs[pmcid]["preflight"])
    monkeypatch.setattr(diag, "_pmc_licensed_figures", lambda pmcid, *a, cs=cases, **k: [cs[pmcid]["record"].model_copy(deep=True)])
    run_dir = sub / "run"
    cfg_init = diag.DiagnosisConfig(candidate_manifest=str(sel_path), benchmark_manifest=str(bench_path),
                                    target_cases=4, max_documents=2)
    diag.run_bone_diagnosis(cfg_init, "synthetic", run_dir,
                            runner_factory=lambda *a: FakeRunner(c1["response"], c1["review"], sub / "fake"))
    st = diag._load_state(run_dir / "state.json")
    assert [c["record"]["metadata"]["pmcid"] for c in st["accepted"]] == ["PMC601"]
    st.pop("document_groups", None)
    cfg = diag.DiagnosisConfig(candidate_manifest=str(sel_path), benchmark_manifest=str(bench_path),
                               target_cases=4, max_documents=3)
    monkeypatch.setattr(diag, "freeze_queue", lambda *a: [c1["assignment"], c2["assignment"], c3["assignment"]])
    write_json(run_dir / "candidate-queue.json", {
        "assignments": [c1["assignment"], c2["assignment"], c3["assignment"]],
        "selection_sha256": sha(sel_path),
    })
    inv = read_json(run_dir / "invocation.json")
    inv["config"]["max_documents"] = 3
    inv["fingerprint"] = digest({k: v for k, v in inv.items() if k != "fingerprint"})
    write_json(run_dir / "invocation.json", inv)
    st["fingerprint"] = inv["fingerprint"]
    st["stop_reason"] = None
    diag._checkpoint(run_dir / "state.json", st)
    (run_dir / "report.json").unlink()
    import shutil
    shutil.rmtree(run_dir / "dataset")
    diag.run_bone_diagnosis(cfg, "synthetic", run_dir, resume=True,
                            runner_factory=lambda *a: FakeRunner(c1["response"], c1["review"], sub / "fake"))
    final_state = diag._load_state(run_dir / "state.json")
    assert final_state["accepted"] == []
    assert {"doi:10.1234/k1", "doi:10.1234/k2", "doi:10.1234/k3", "doi:10.1234/k4",
            "pmcid:PMC601", "pmcid:PMC602", "pmcid:PMC603"} <= set(final_state["blocked_documents"])


def test_iter3_r2_uppercase_hex_benchmark_overlap_blocked(tmp_path, monkeypatch):
    import test_localization_pipeline as loc_fixtures
    from finetune_data_lab import detection_pipeline, supervision_audit
    _, index = loc_fixtures.material(tmp_path, monkeypatch)
    synth_sha = "a" * 64
    synth_pix = "b" * 64
    # Uppercase hex in benchmark manifest itself is rejected by exclude_benchmark_groups.
    valid_row = btxrd_curated.read_rows(index / "eligible.jsonl")[0]
    valid_pix = valid_row["image"]["integrity"]["pixel_sha256"]
    upper_pix_bench = {"purpose": "evaluation_only", "images": [{"sha256": "0" * 64, "pixel_sha256": valid_pix.upper()}]}
    with pytest.raises(ValueError, match="invalid benchmark pixel_sha256"):
        curated_source.load_btxrd_quality_index(index, benchmark_manifest=upper_pix_bench)
    # Direct end-to-end check on localization_export L265 and detection_export L242 with uppercase valid=False row.
    clean_bench = {"purpose": "evaluation_only", "images": [{"sha256": synth_sha, "pixel_sha256": synth_pix}]}
    clean_bench_path = tmp_path / "clean-upper.json"; write_json(clean_bench_path, clean_bench)
    loc_res = localization.build_localization_dataset(index, tmp_path / "loc-upper", target=1,
                                                      benchmark_manifest=clean_bench_path)
    loc_pkg = Path(loc_res["dataset"])
    captured = []
    real_keyed = curated_source._keyed
    def _cap_keyed(rows):
        mapping = real_keyed(rows)
        if any(isinstance(r, dict) and "image_id" in r and "source_quality" not in r for r in rows):
            captured.append(mapping)
        return mapping
    real_excl = quality.exclude_benchmark_groups
    def _inject_upper(records, b):
        row = next(iter(captured[-1].values()))
        row["image"] = {"valid": False, "integrity": {"sha256": synth_sha.upper(), "pixel_sha256": synth_pix.upper()}}
        return real_excl(records, b)
    with monkeypatch.context() as m:
        m.setattr(curated_source, "_keyed", _cap_keyed)
        m.setattr(quality, "exclude_benchmark_groups", _inject_upper)
        with pytest.raises(ValueError, match="overlaps evaluation identities"):
            localization_export.verify_localization_export(loc_pkg)

    audit_dir = tmp_path / "abs-upper"
    supervision_audit.audit_supervision(index, audit_dir)
    loc_res2 = localization.build_localization_dataset(index, tmp_path / "loc-upper2", target=1)
    det_res = detection_pipeline.build_detection_dataset(
        Path(loc_res2["dataset"]), index, tmp_path / "det-upper", absence_audit=audit_dir,
        positive_target=1, negative_target=1,
    )
    det_pkg = Path(det_res["dataset"])
    rep_det = read_json(det_pkg / "report.json")
    rep_det["metadata"]["benchmark_manifest"] = clean_bench
    rep_det["metadata"]["execution_request"]["benchmark_manifest_sha256"] = digest(clean_bench)
    rep_det["metadata"]["config_fingerprint"] = digest(rep_det["metadata"]["execution_request"])
    write_json(det_pkg / "report.json", rep_det)
    man_det = read_json(det_pkg / "manifest.json")
    man_det["metadata"] = rep_det["metadata"]
    man_det["artifacts"]["report.json"] = sha(det_pkg / "report.json")
    write_json(det_pkg / "manifest.json", man_det)
    real_ctx = detection_export._source_context
    def _upper_ctx(*a, **kw):
        src_m, origs = real_ctx(*a, **kw)
        return src_m, [*origs, {"source_id": "upper-bad",
                                "image": {"valid": False, "integrity": {"sha256": synth_sha.upper(), "pixel_sha256": synth_pix.upper()}},
                                "original_labels": {"tumor": "0"}, "source_quality": {"status": "quarantined"}}]
    with monkeypatch.context() as m:
        m.setattr(detection_export, "_source_context", _upper_ctx)
        with pytest.raises(ValueError, match="overlaps evaluation identities"):
            detection_export._rederive(det_pkg, rep_det["metadata"])


def test_iter3_r2_curated_source_uppercase_invalid_row_blocked(tmp_path, monkeypatch):
    q_dir = tmp_path / "cur-upper"
    q_dir.mkdir()
    archive, *_ = btxrd_prepared.material(q_dir, monkeypatch, corrupt_image=True)
    src_q, idx_q = q_dir / "prepared", q_dir / "quality"
    btxrd_prepared.corpus.prepare_corpus(archive, src_q)
    btxrd_curated.curation.curate_corpus(src_q, idx_q)
    synth_sha = "a" * 64
    synth_pix = "b" * 64
    bench = {
        "purpose": "evaluation_only",
        "images": [{"sha256": synth_sha, "pixel_sha256": synth_pix}],
        "raw_images_version": "raw-image-identities-1",
        "raw_images": [{"sha256": synth_sha}],
    }
    # Inject uppercase integrity on the quarantined row right as exclude_benchmark_groups runs.
    orig_excl = curated_source.exclude_benchmark_groups
    orig_rows = curated_source._rows
    captured_decisions = []
    def _cap_rows(text):
        rs = orig_rows(text)
        if rs and "source_quality" in rs[0]:
            captured_decisions.append(rs)
        return rs
    def _mutate_after_gate(cohort, b):
        # Load decision dict mutation happens via dict identity in decisions.values() if we patch reserved_bytes? No, patch exclude_benchmark_groups!
        # curated_source calls exclude_benchmark_groups on line 280, right before reading integrity on lines 284-291.
        for r in captured_decisions[0]:
            if r["source_quality"]["status"] == "quarantined":
                r["image"]["integrity"] = {"sha256": synth_sha.upper(), "pixel_sha256": synth_pix.upper()}
        return orig_excl(cohort, b)
    monkeypatch.setattr(curated_source, "_rows", _cap_rows)
    monkeypatch.setattr(curated_source, "exclude_benchmark_groups", _mutate_after_gate)
    loaded, report = curated_source.load_btxrd_quality_index(idx_q, benchmark_manifest=bench)
    assert loaded == [] and report["loaded_eligible_records"] == 0
    assert report["benchmark_exclusions"]
    assert report["benchmark_exclusions"][-1]["reason"] == "full_original_source_group_identity_match"
    assert synth_sha in report["benchmark_exclusions"][-1]["matched_image_sha256"]
    assert synth_pix in report["benchmark_exclusions"][-1]["matched_pixel_sha256"]


def test_iter3_r3_record_images_e2e_bare_string_excluded(tmp_path):
    data = tmp_path / "data"; runs = tmp_path / "runs"; runs.mkdir()
    pkg = data / "benchmarks/dolchid-rrg-cbct-holdout-v1"
    (pkg / "images").mkdir(parents=True)
    img_sha = "c" * 64
    (pkg / "images/abc.png").write_bytes(b"synthetic")
    (pkg / "test.jsonl").write_text(jsonl([{
        "sample_id": "s1", "patient_id": "DOLCHID:1", "split": "test", "images": "images/abc.png",
    }]))
    write_json(pkg / "manifest.json", {"artifacts": {"images/abc.png": {"sha256": img_sha}}})
    write_json(data / "catalog.json", {"assets": [
        {"path": "benchmarks/dolchid-rrg-cbct-holdout-v1", "splits": {"test": 1}},
    ]})
    hist = rrg_history.index(data, runs)
    assert img_sha in rrg_history.excluded_images(hist, "train")


def test_iter3_r5_ct_training_verify_blocks_uppercase_denied_hash(tmp_path, monkeypatch):
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location(
        "build_bone_rrg_ct_training_r5",
        Path(scripts_dir) / "build_bone_rrg_ct_training.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    datasets = tmp_path / "datasets"; runs = tmp_path / "runs"; runs.mkdir()
    holdout = datasets / "benchmarks/bone-rrg-3d-holdout-v2"; holdout.mkdir(parents=True)
    write_json(holdout / "manifest.json", {"artifacts": {}})
    meta = tmp_path / "meta.csv"; meta.write_text("synthetic")
    publish = tmp_path / "publish"; publish.mkdir()
    selected_exam = {
        "study_id": "study-ok", "source_patient_group": "p-ok", "report": "Findings: Normal.\nImpression: Normal.",
        "report_sha256": mod.text_pin("Findings: Normal.\nImpression: Normal."), "source_volumes": [{"phase": None}],
    }
    blocked_exam = {
        "study_id": "study-blk", "source_patient_group": "p-blk", "report": "Findings: Normal.\nImpression: Normal.",
        "report_sha256": mod.text_pin("Findings: Normal.\nImpression: Normal."), "source_volumes": [],
    }
    other_pkg = datasets / "benchmarks/dolchid-rrg-cbct-holdout-v1"; other_pkg.mkdir(parents=True)
    (other_pkg / "test.jsonl").write_text(jsonl([{
        "sample_id": "h1", "patient_id": "CancerVerse:p-blk", "exam_id": "study-blk",
        "split": "test", "image": "images/x.png",
    }]))
    (publish / "vol.nii.gz").write_bytes(b"synthetic-ct-volume-r5")
    vol_sha = sha(publish / "vol.nii.gz")
    write_json(other_pkg / "manifest.json", {"artifacts": {"images/x.png": {"sha256": vol_sha}}})
    write_json(datasets / "catalog.json", {"assets": [
        {"path": "benchmarks/dolchid-rrg-cbct-holdout-v1", "splits": {"test": 1}},
    ]})
    monkeypatch.setattr(mod, "source_pool", lambda *a, **k: ([], set(), set(), set(), {"p": "1"}))
    monkeypatch.setattr(mod, "negative_candidates", lambda _m, _k, deny, held: ([selected_exam, blocked_exam], 2))
    monkeypatch.setattr(mod, "evidence", lambda src: (["Normal."], "Normal.", "neg", []))
    monkeypatch.setattr(mod, "isolated", lambda text: ("Normal.", "Normal."))
    monkeypatch.setattr(mod, "phase_order", lambda *a: [])
    write_json(publish / "receipt.json", {"study_id": "study-ok", "volumes": {}})
    (publish / "train.jsonl").write_text(jsonl([{
        "exam_id": "study-ok", "patient_id": "CancerVerse:p-ok",
        "findings": "Normal.", "impression": "Normal.", "images": ["vol.nii.gz"],
    }]))
    (publish / "labels.jsonl").write_text(jsonl([{
        "exam_id": "study-ok", "source_receipt": "receipt.json",
        "volumes": [{"path": "vol.nii.gz", "sha256": vol_sha.upper(), "phase": None}],
    }]))
    (publish / "clinical_evidence.jsonl").write_text(jsonl([{
        "exam_id": "study-ok", "publisher_report": selected_exam["report"],
        "report_sha256": selected_exam["report_sha256"], "supported_quotes": ["Normal."],
    }]))
    files = {p.relative_to(publish).as_posix(): sha(p) for p in publish.rglob("*") if p.is_file() and p.name != "manifest.json"}
    write_json(publish / "manifest.json", {
        "version": mod.VERSION, "parents": {"p": "1"}, "frozen_holdout_sha256": sha(holdout / "manifest.json"), "files": files,
    })
    write_json(publish.with_suffix(".validation.json"), {"splits": {"train": 1}, "manifest_sha256": sha(publish / "manifest.json")})
    with pytest.raises(ValueError, match="denied image hash"):
        mod.verify(publish, datasets, meta, run_root=runs)
    # Non-string volume sha256 fails closed cleanly.
    (publish / "labels.jsonl").write_text(jsonl([{
        "exam_id": "study-ok", "source_receipt": "receipt.json",
        "volumes": [{"path": "vol.nii.gz", "sha256": None, "phase": None}],
    }]))
    files = {p.relative_to(publish).as_posix(): sha(p) for p in publish.rglob("*") if p.is_file() and p.name != "manifest.json"}
    write_json(publish / "manifest.json", {
        "version": mod.VERSION, "parents": {"p": "1"}, "frozen_holdout_sha256": sha(holdout / "manifest.json"), "files": files,
    })
    write_json(publish.with_suffix(".validation.json"), {"splits": {"train": 1}, "manifest_sha256": sha(publish / "manifest.json")})
    with pytest.raises(ValueError, match="missing image hash"):
        mod.verify(publish, datasets, meta, run_root=runs)


def test_iter3_r6_export_publish_dataset_handles_case_linkage_none(tmp_path):
    import test_quality_export as qe_fixtures
    img = tmp_path / "img.png"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(img)
    raw = img.read_bytes()
    pin = _bytes_sha(raw)
    info = quality.inspect_image_bytes(raw, pin)
    rec = EvidenceRecord(
        id="c1", source="custom", source_id="c1", url="https://example.invalid",
        license="cc0-1.0", evidence="a bright round mark is visible.", group_id="g1", split="train",
        images=[ImageRef(path=str(img), sha256=pin)],
        metadata={"image_integrity": [info], "case_linkage": None},
    )
    smp = qe_fixtures.sample(rec, identifier="s1", answer="Round.")
    # Must NOT raise AttributeError: 'NoneType' object has no attribute 'get' at export.py:718.
    with pytest.raises(ValueError, match="case export requires per-sample AI audit records"):
        export.export_dataset([smp], [rec], tmp_path / "out", metadata={"pmc_pairing_mode": "figure"})


@pytest.mark.parametrize("text", [
    # N1: both orders on its/whose multi-sentence loop
    "Suspected Exampleoma, and its WHO grade II was uncertain. Exampleoma was confirmed, and its WHO grade II was uncertain.",
    "Exampleoma was confirmed, and its WHO grade II was uncertain. Suspected Exampleoma, and its WHO grade II was uncertain.",
    # N2: possessive and confirmed-verb branches with pre-entity modifiers
    "Probable Exampleoma's WHO grade II was noted.",
    "Favored Exampleoma\u2019s WHO grade II was evaluated.",
    "Suspected Exampleoma's WHO grade II was reported.",
    "Probable Exampleoma was diagnosed, and WHO grade II was uncertain.",
    "Probable Exampleoma was confirmed, and WHO grade II was uncertain.",
    "Likely Exampleoma was present, and WHO grade II was uncertain.",
    "Suspected Exampleoma was confirmed, and WHO grade II was uncertain.",
    "Favored Exampleoma was established, and WHO grade II was uncertain.",
    # N3: L109 & _trailing_mod modifiers
    "Exampleoma, WHO grade II, and it may be favored.",
    "Exampleoma, WHO grade II, and yet probable.",
    "Exampleoma, WHO grade II, and (probable).",
    "Exampleoma, WHO grade II, and which is probable.",
    "Exampleoma, WHO grade II, and although probable.",
    "Exampleoma, WHO grade II, and not yet confirmed.",
    "Exampleoma, WHO grade II, and definitely probable.",
    "Exampleoma, WHO grade II, and very likely.",
    "Exampleoma, WHO grade II, and highly probable.",
    "Exampleoma, WHO grade II, and strongly favored.",
    "Exampleoma, WHO grade II, and clinically suspected.",
    # N4: property_first with pre-qualified second mention
    "WHO grade II of Exampleoma was uncertain; probable Exampleoma.",
])
def test_iter3_n1_to_n4_entity_cohort_bypasses_blocked(text):
    record, raw, value = entity_value(attribute_text=text)
    result = cohort_receipt(record, raw, value)
    assert result["decision"]["attribute_decisions"][0]["status"] == "blocking"
    assert cohort.cohort_decision(result) == "uncertain"


@pytest.mark.parametrize("text", [
    "Exampleoma, WHO grade II, and immunohistochemistry confirmed it.",
    "Exampleoma was confirmed, and margins were clear, and its WHO grade II was uncertain.",
    "Other findings were suspected. Exampleoma was confirmed, and its WHO grade II was uncertain.",
    "Exampleoma was confirmed; Exampleoma, WHO grade II, was resected.",
    "Exampleoma, WHO grade II, was confirmed by biopsy.",
    "Exampleoma, WHO grade II, with confirmed margins.",
    "Exampleoma was confirmed, and its WHO grade II was not confirmed.",
])
def test_iter3_n1_to_n4_entity_cohort_positive_controls(text):
    record, raw, value = entity_value(attribute_text=text)
    result = cohort_receipt(record, raw, value)
    assert cohort.cohort_decision(result) == "eligible"
    assert result["decision"]["attribute_decisions"][0]["status"] == "ancillary_supported"


def test_iter3_n5_n6_spine_trial_framework_receipt_type_and_duplicate_bytes(tmp_path):
    import os
    import shutil
    # N5: valid non-dict JSON receipt raises ValueError (not AttributeError).
    out = tmp_path / "out"; out.mkdir()
    rpath = out / "worker-inputs.json"
    for payload in ("[]", "null"):
        rpath.write_text(payload)
        with pytest.raises(ValueError, match="Worker receipt must be an object"):
            stf._worker("trl", out, out, out, out, rpath, out / "child", 1)

    # N6: hardlink alias and byte-identical copied PNG are rejected by _view.
    for mode in ("hardlink", "copy"):
        sub = tmp_path / f"dup-{mode}"; sub.mkdir()
        trial = spine_fixture(sub)
        acc = [json.loads(line) for line in (trial / "accepted.jsonl").read_text().splitlines() if line.strip()]
        trl = [json.loads(line) for line in (trial / "trl/eval.jsonl").read_text().splitlines() if line.strip()]
        lf = [json.loads(line) for line in (trial / "llamafactory/eval.jsonl").read_text().splitlines() if line.strip()]
        src_img = trial / acc[0]["images"][0]
        alias_rel = f"images/{mode}-0.png"
        alias_path = trial / alias_rel
        if mode == "hardlink":
            os.link(src_img, alias_path)
        else:
            shutil.copyfile(src_img, alias_path)
        acc[1]["images"] = [alias_rel]
        acc[1]["image_sha256"] = acc[0]["image_sha256"]
        trl[1]["images"] = [alias_rel]
        lf[1]["images"] = [alias_rel]
        (trial / "accepted.jsonl").write_text(jsonl(acc))
        (trial / "trl/eval.jsonl").write_text(jsonl(trl))
        (trial / "llamafactory/eval.jsonl").write_text(jsonl(lf))
        with pytest.raises(ValueError, match="one-image evaluation"):
            stf._view(trial, sub / "scratch", question=acc[0]["question"])


# ---------------------------------------------------------------------------
# Iteration 4 regression tests (F1: transitive resume/prior_state closure &
# preflight symlinks; F2: volume sha256 format & manifest pin binding)
# ---------------------------------------------------------------------------

def test_iter4_f1_diagnosis_legacy_resume_preflight_bridge(tmp_path, monkeypatch):
    # R1f: legacy checkpoint with PMC271(train,{t1,t2}) and PMC273(test,{t3,t4}) in accepted,
    # empty document_groups, and preflights/PMC272.json({t2,t3}) bridging them on disk.
    ca = _build_diag_case(tmp_path, "PMC271", "train", doi="10.1234/t1", extra_dois=["10.1234/t2"],
                          colors=((10, 20, 30), (11, 20, 30)))
    cb = _build_diag_case(tmp_path, "PMC272", "train", doi="10.1234/t2", extra_dois=["10.1234/t3"],
                          colors=((20, 30, 40), (21, 30, 40)))
    cb["preflight"]["status"] = "preflight_rejected"
    cb["preflight"]["reasons"] = [{"reason": "license_excluded"}]
    cc = _build_diag_case(tmp_path, "PMC273", "test", doi="10.1234/t3", extra_dois=["10.1234/t4"],
                          colors=((30, 40, 50), (31, 40, 50)))
    sel_path, bench_path = _make_diag_selection_and_benchmark(tmp_path, [ca, cb, cc])
    cases = {c["pmcid"]: c for c in (ca, cc)}
    monkeypatch.setattr(diag, "verify_trial_candidates", lambda p: read_json(p))
    monkeypatch.setattr(diag, "freeze_queue", lambda *a: [ca["assignment"], cc["assignment"]])
    monkeypatch.setattr(diag, "preflight_pmc_document", lambda pmcid, *a, cs=cases, **k: cs[pmcid]["preflight"])
    monkeypatch.setattr(diag, "_pmc_licensed_figures", lambda pmcid, *a, cs=cases, **k: [cs[pmcid]["record"].model_copy(deep=True)])
    run_dir = tmp_path / "run"
    cfg = diag.DiagnosisConfig(candidate_manifest=str(sel_path), benchmark_manifest=str(bench_path),
                               target_cases=4, max_documents=2)
    diag.run_bone_diagnosis(cfg, "synthetic", run_dir,
                            runner_factory=lambda *a: FakeRunner(ca["response"], ca["review"], tmp_path / "fake"))
    st = diag._load_state(run_dir / "state.json")
    assert {c["record"]["metadata"]["pmcid"] for c in st["accepted"]} == {"PMC271", "PMC273"}
    st["document_groups"] = []
    diag._checkpoint(run_dir / "state.json", st)
    write_json(run_dir / "preflights/PMC272.json", cb["preflight"])
    (run_dir / "report.json").unlink()
    with pytest.raises(ValueError, match="Parent original document cross-partition conflict"):
        diag.run_bone_diagnosis(cfg, "synthetic", run_dir, resume=True,
                                runner_factory=lambda *a: FakeRunner(ca["response"], ca["review"], tmp_path / "fake"))


def test_iter4_f1_expansion_resume_transitive_bridges(tmp_path, monkeypatch):
    # Shared helper creating a valid parent run + child run with accepted PMC306(val) and PMC307(test).
    case_p = _build_diag_case(tmp_path, "PMC300", "train", colors=((1, 2, 3), (4, 5, 6)))
    case_v = _build_diag_case(tmp_path, "PMC306", "validation", doi="10.1234/ok2",
                              colors=((5, 15, 25), (35, 45, 55)), use_diag_source=True)
    case_t = _build_diag_case(tmp_path, "PMC307", "test", doi="10.1234/ok3",
                              colors=((15, 25, 35), (45, 55, 65)), use_diag_source=True)
    case_bridge = _build_diag_case(tmp_path, "PMC888", "train", doi="10.1234/ok2", extra_dois=["10.1234/ok3"],
                                   colors=((25, 35, 45), (55, 65, 75)), use_diag_source=True)
    case_bridge["preflight"]["status"] = "preflight_rejected"
    case_bridge["preflight"]["reasons"] = [{"reason": "original_license_not_allowed"}]
    sel_path, bench_path = _make_diag_selection_and_benchmark(tmp_path, [case_p, case_v, case_t, case_bridge])
    monkeypatch.setattr(diag, "verify_trial_candidates", lambda p: read_json(p))
    monkeypatch.setattr(exp, "verify_trial_candidates", lambda p: read_json(p))
    monkeypatch.setattr(diag, "freeze_queue", lambda *a: [case_p["assignment"]])
    monkeypatch.setattr(diag, "preflight_pmc_document", lambda *a, **k: case_p["preflight"])
    monkeypatch.setattr(diag, "_pmc_licensed_figures", lambda *a, **k: [case_p["record"].model_copy(deep=True)])
    parent = tmp_path / "parent"
    diag.run_bone_diagnosis(
        diag.DiagnosisConfig(candidate_manifest=str(sel_path), benchmark_manifest=str(bench_path),
                             target_cases=4, max_documents=1),
        "synthetic", parent, runner_factory=lambda *a: FakeRunner(case_p["response"], case_p["review"], tmp_path / "pf"),
    )
    child_cases = {c["pmcid"]: c for c in (case_v, case_t)}
    exp_cfg = exp.ExpansionConfig(continue_from=str(parent), candidate_manifest=str(sel_path),
                                  benchmark_manifest=str(bench_path), target_cases=6, max_documents=2)
    monkeypatch.setattr(exp, "continuation_queue", lambda *a: [case_v["assignment"], case_t["assignment"]])
    monkeypatch.setattr(exp, "preflight_pmc_document", lambda pmcid, *a, cs=child_cases, **k: cs[pmcid]["preflight"])
    monkeypatch.setattr(exp, "_collect", lambda pf, *a, cs=child_cases, **k: [cs[pf["pmcid"]]["record"].model_copy(deep=True)])

    # R4b: transitive seen_documents conflict through document_groups.
    c_r4b = tmp_path / "child-r4b"
    exp.expand_bone_diagnosis(exp_cfg, "synthetic", c_r4b,
                              runner_factory=lambda *a: FakeRunner(case_v["response"], case_v["review"], tmp_path / "cf-b"))
    s_b = diag._load_state(c_r4b / "state.json")
    s_b["accepted"] = [c for c in s_b["accepted"] if c["record"]["metadata"]["pmcid"] in {"PMC300", "PMC306"}]
    s_b.pop("blocked_documents", None)
    s_b["seen_documents"] = {
        "doi:10.1234/ok2": {"pmcid": "PMC306", "split": "validation"},
        "doi:10.1234/bridge": {"pmcid": "PMC999", "split": "test"},
    }
    s_b["document_groups"] = [["doi:10.1234/ok2", "doi:10.1234/bridge", "pmcid:PMC888"]]
    diag._checkpoint(c_r4b / "state.json", s_b)
    (c_r4b / "report.json").unlink()
    with pytest.raises(ValueError, match="Parent original document cross-partition conflict"):
        exp.expand_bone_diagnosis(exp_cfg, "synthetic", c_r4b, resume=True,
                                  runner_factory=lambda *a: FakeRunner(case_v["response"], case_v["review"], tmp_path / "cf-b"))

    # R4c (orphan preflight, no outcome) and R4e (preflight + outcomes entry).
    for mode in ("r4c_orphan", "r4e_with_outcome", "r4e_single_accepted_outcome"):
        c_dir = tmp_path / f"child-{mode}"
        exp.expand_bone_diagnosis(exp_cfg, "synthetic", c_dir,
                                  runner_factory=lambda *a, m=mode: FakeRunner(case_v["response"], case_v["review"], tmp_path / f"cf-{m}"))
        st = diag._load_state(c_dir / "state.json")
        st.pop("blocked_documents", None)
        st.pop("document_groups", None)
        if mode == "r4e_with_outcome":
            st["outcomes"].append({"pmcid": "PMC888", "split": "train", "status": "rejected",
                                   "reason": "preflight:original_license_not_allowed"})
        elif mode == "r4e_single_accepted_outcome":
            st["accepted"] = [c for c in st["accepted"] if c["record"]["metadata"]["pmcid"] in {"PMC300", "PMC306"}]
            st["seen_documents"].pop("doi:10.1234/ok3", None)
            st["seen_documents"].pop("pmcid:PMC307", None)
            st["outcomes"] = [o for o in st["outcomes"] if o["pmcid"] != "PMC307"] + [
                {"pmcid": "PMC888", "split": "train", "status": "rejected",
                 "reason": "preflight:original_license_not_allowed"}
            ]
        write_json(c_dir / "preflights/PMC888.json", case_bridge["preflight"])
        diag._checkpoint(c_dir / "state.json", st)
        (c_dir / "report.json").unlink()
        with pytest.raises(ValueError, match="Parent original document cross-partition conflict"):
            exp.expand_bone_diagnosis(exp_cfg, "synthetic", c_dir, resume=True,
                                      runner_factory=lambda *a, m=mode: FakeRunner(case_v["response"], case_v["review"], tmp_path / f"cf-{m}"))


def test_iter4_f1_prior_state_orphan_preflight_and_symlink_rejected(tmp_path):
    # R4d: orphan preflights/PMC888.json (no outcomes entry) bridging accepted PMC306(val) and PMC307(test).
    parent = tmp_path / "parent-r4d"
    c_val = _build_diag_case(tmp_path, "PMC306", "validation", doi="10.1234/ok2",
                             colors=((10, 20, 30), (11, 20, 30)))
    c_test = _build_diag_case(tmp_path, "PMC307", "test", doi="10.1234/ok3",
                              colors=((40, 50, 60), (41, 50, 60)))
    c_bridge = _build_diag_case(tmp_path, "PMC888", "train", doi="10.1234/ok2", extra_dois=["10.1234/ok3"],
                                colors=((70, 80, 90), (71, 80, 90)))
    write_json(parent / "preflights/PMC306.json", c_val["preflight"])
    write_json(parent / "preflights/PMC307.json", c_test["preflight"])
    write_json(parent / "preflights/PMC888.json", c_bridge["preflight"])
    diag._checkpoint(parent / "state.json", {
        "accepted": [
            {"case_id": "cv", "split": "validation", "document_keys": ["pmcid:PMC306", "doi:10.1234/ok2"],
             "record": c_val["record"].model_dump(mode="json")},
            {"case_id": "ct", "split": "test", "document_keys": ["pmcid:PMC307", "doi:10.1234/ok3"],
             "record": c_test["record"].model_dump(mode="json")},
        ],
        "outcomes": [
            {"pmcid": "PMC306", "split": "validation", "status": "accepted"},
            {"pmcid": "PMC307", "split": "test", "status": "accepted"},
        ],
    })
    with pytest.raises(ValueError, match="Parent original document cross-partition conflict"):
        exp.prior_state([parent])

    # Symlinked preflight receipt rejected by _preflight_document_groups, _parent_document_groups, and prior_state.
    sym_run = tmp_path / "sym-run"
    (sym_run / "preflights").mkdir(parents=True)
    target = tmp_path / "outside.json"
    write_json(target, c_bridge["preflight"])
    (sym_run / "preflights/PMC888.json").symlink_to(target)
    diag._checkpoint(sym_run / "state.json", {"accepted": [], "outcomes": []})
    with pytest.raises(ValueError, match="Symlinked preflight receipt"):
        diag._preflight_document_groups(sym_run)
    with pytest.raises(ValueError, match="Symlinked preflight receipt"):
        exp._parent_document_groups([sym_run])
    with pytest.raises(ValueError, match="Symlinked preflight receipt"):
        exp.prior_state([sym_run])


def test_iter4_f2_ct_training_verify_rejects_malformed_and_masked_volume_hash(tmp_path, monkeypatch):
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location(
        "build_bone_rrg_ct_training_f2",
        Path(scripts_dir) / "build_bone_rrg_ct_training.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    datasets = tmp_path / "datasets"; runs = tmp_path / "runs"; runs.mkdir()
    holdout = datasets / "benchmarks/bone-rrg-3d-holdout-v2"; holdout.mkdir(parents=True)
    write_json(holdout / "manifest.json", {"artifacts": {}})
    meta = tmp_path / "meta.csv"; meta.write_text("synthetic")
    publish = tmp_path / "publish"; publish.mkdir()
    vol_path = publish / "vol.nii.gz"
    vol_path.write_bytes(b"SYNTHETIC_DENIED_VOLUME")
    real_sha = sha(vol_path)
    selected_exam = {
        "study_id": "study-ok", "source_patient_group": "p-ok", "report": "Findings: Normal.\nImpression: Normal.",
        "report_sha256": mod.text_pin("Findings: Normal.\nImpression: Normal."), "source_volumes": [{"phase": None}],
    }
    other_pkg = datasets / "benchmarks/dolchid-rrg-cbct-holdout-v1"; other_pkg.mkdir(parents=True)
    (other_pkg / "test.jsonl").write_text(jsonl([{
        "sample_id": "h1", "patient_id": "CancerVerse:p-blk", "exam_id": "study-blk",
        "split": "test", "image": "images/x.png",
    }]))
    write_json(other_pkg / "manifest.json", {"artifacts": {"images/x.png": {"sha256": real_sha}}})
    write_json(datasets / "catalog.json", {"assets": [
        {"path": "benchmarks/dolchid-rrg-cbct-holdout-v1", "splits": {"test": 1}},
    ]})
    monkeypatch.setattr(mod, "source_pool", lambda *a, **k: ([], set(), set(), set(), {"p": "1"}))
    monkeypatch.setattr(mod, "negative_candidates", lambda _m, _k, deny, held: ([selected_exam], 1))
    monkeypatch.setattr(mod, "evidence", lambda src: (["Normal."], "Normal.", "neg", []))
    monkeypatch.setattr(mod, "isolated", lambda text: ("Normal.", "Normal."))
    monkeypatch.setattr(mod, "phase_order", lambda *a: [])
    write_json(publish / "receipt.json", {"study_id": "study-ok", "volumes": {}})
    (publish / "train.jsonl").write_text(jsonl([{
        "exam_id": "study-ok", "patient_id": "CancerVerse:p-ok",
        "findings": "Normal.", "impression": "Normal.", "images": ["vol.nii.gz"],
    }]))
    (publish / "clinical_evidence.jsonl").write_text(jsonl([{
        "exam_id": "study-ok", "publisher_report": selected_exam["report"],
        "report_sha256": selected_exam["report_sha256"], "supported_quotes": ["Normal."],
    }]))

    def _rehash(claimed_sha):
        (publish / "labels.jsonl").write_text(jsonl([{
            "exam_id": "study-ok", "source_receipt": "receipt.json",
            "volumes": [{"path": "vol.nii.gz", "sha256": claimed_sha, "phase": None}],
        }]))
        files = {p.relative_to(publish).as_posix(): sha(p) for p in publish.rglob("*") if p.is_file() and p.name != "manifest.json"}
        write_json(publish / "manifest.json", {
            "version": mod.VERSION, "parents": {"p": "1"}, "frozen_holdout_sha256": sha(holdout / "manifest.json"), "files": files,
        })
        write_json(publish.with_suffix(".validation.json"), {"splits": {"train": 1}, "manifest_sha256": sha(publish / "manifest.json")})

    for bad_val, pattern in (
        ("", "invalid image hash"),
        ("   ", "invalid image hash"),
        ("abcd", "invalid image hash"),
        ("g" * 64, "invalid image hash"),
        (None, "missing image hash"),
        (123, "missing image hash"),
        ("a" * 64, "volume hash mismatch"),
        (real_sha.upper(), "denied image hash"),
    ):
        _rehash(bad_val)
        with pytest.raises(ValueError, match=pattern):
            mod.verify(publish, datasets, meta, run_root=runs)

    # Missing volume file on disk / manifest cannot pass with a fabricated valid hash.
    vol_path.unlink()
    _rehash("a" * 64)
    with pytest.raises(ValueError, match="missing volume file"):
        mod.verify(publish, datasets, meta, run_root=runs)

    # Positive control: non-denied volume with matching manifest pin passes cleanly.
    vol_path.write_bytes(b"SYNTHETIC_ALLOWED_VOLUME")
    allowed_sha = sha(vol_path)
    _rehash(allowed_sha)
    res = mod.verify(publish, datasets, meta, run_root=runs)
    assert res["status"] == "passed" and res["ct_exams_replayed"] == 1


# ---------------------------------------------------------------------------
# Iteration 5 regression tests (N1-N4)
# ---------------------------------------------------------------------------

def _refresh_child_parent_pin(child_dir: Path, parent_dir: Path) -> None:
    inv = read_json(child_dir / "invocation.json")
    inv.pop("fingerprint", None)
    inv["parents"][str(parent_dir.resolve())]["state.json"] = sha(parent_dir / "state.json")
    inv["fingerprint"] = digest(inv)
    write_json(child_dir / "invocation.json", inv)
    state = diag._load_state(child_dir / "state.json")
    state["fingerprint"] = inv["fingerprint"]
    diag._checkpoint(child_dir / "state.json", state)


def test_iter5_n1_expansion_resume_blocks_conflicting_inherited_pixels(tmp_path, monkeypatch):
    case_p = _build_diag_case(tmp_path, "PMC300", "train", colors=((1, 2, 3), (4, 5, 6)))
    case_v = _build_diag_case(tmp_path, "PMC306", "validation", doi="10.1234/ok2",
                              colors=((10, 20, 30), (41, 50, 60)), use_diag_source=True)
    case_rej = _build_diag_case(tmp_path, "PMC301", "test", doi="10.1234/rej",
                                colors=((10, 20, 30), (71, 80, 90)), use_diag_source=True)
    sel_path, bench_path = _make_diag_selection_and_benchmark(tmp_path, [case_p, case_v, case_rej])
    monkeypatch.setattr(diag, "verify_trial_candidates", lambda p: read_json(p))
    monkeypatch.setattr(exp, "verify_trial_candidates", lambda p: read_json(p))
    monkeypatch.setattr(diag, "freeze_queue", lambda *a: [case_p["assignment"]])
    monkeypatch.setattr(diag, "preflight_pmc_document", lambda *a, **k: case_p["preflight"])
    monkeypatch.setattr(diag, "_pmc_licensed_figures", lambda *a, **k: [case_p["record"].model_copy(deep=True)])
    parent = tmp_path / "parent-n1"
    diag.run_bone_diagnosis(
        diag.DiagnosisConfig(candidate_manifest=str(sel_path), benchmark_manifest=str(bench_path),
                             target_cases=4, max_documents=1),
        "synthetic", parent,
        runner_factory=lambda *a: FakeRunner(case_p["response"], case_p["review"], tmp_path / "pf-n1"),
    )
    exp_cfg = exp.ExpansionConfig(continue_from=str(parent), candidate_manifest=str(sel_path),
                                  benchmark_manifest=str(bench_path), target_cases=4, max_documents=1)
    monkeypatch.setattr(exp, "continuation_queue", lambda *a: [case_v["assignment"]])
    monkeypatch.setattr(exp, "preflight_pmc_document", lambda *a, **k: case_v["preflight"])
    monkeypatch.setattr(exp, "_collect", lambda *a, **k: [case_v["record"].model_copy(deep=True)])
    child = tmp_path / "child-n1"
    exp.expand_bone_diagnosis(
        exp_cfg, "synthetic", child,
        runner_factory=lambda *a: FakeRunner(case_v["response"], case_v["review"], tmp_path / "cf-n1"),
    )
    # Confirm clean resume succeeds with valid bindings before introducing parent pixel conflict.
    (child / "report.json").unlink()
    shutil.rmtree(child / "dataset")
    ok = exp.expand_bone_diagnosis(
        exp_cfg, "synthetic", child, resume=True,
        runner_factory=lambda *a: FakeRunner(case_v["response"], case_v["review"], tmp_path / "cf-n1"),
    )
    assert ok["accepted_cases"] == 2

    # Legacy parent records rejected PMC301 sharing pixel (10, 20, 30) with child's accepted PMC306.
    write_json(parent / "preflights/PMC301.json", case_rej["preflight"])
    write_json(parent / "collected/PMC301.json",
               {"records": [case_rej["record"].model_dump(mode="json")], "issues": []})
    pstate = diag._load_state(parent / "state.json")
    pstate["outcomes"].append({"pmcid": "PMC301", "split": "test", "status": "rejected", "reason": "synthetic"})
    diag._checkpoint(parent / "state.json", pstate)

    cstate = diag._load_state(child / "state.json")
    cstate.pop("blocked_pixels", None)
    cstate.pop("blocked_documents", None)
    diag._checkpoint(child / "state.json", cstate)
    _refresh_child_parent_pin(child, parent)
    (child / "report.json").unlink()
    shutil.rmtree(child / "dataset")
    with pytest.raises(ValueError, match="Parent collected pixel alias requires quarantine"):
        exp.expand_bone_diagnosis(
            exp_cfg, "synthetic", child, resume=True,
            runner_factory=lambda *a: FakeRunner(case_v["response"], case_v["review"], tmp_path / "cf-n1"),
        )


def test_iter5_n2_expansion_resume_blocks_conflicting_inherited_documents(tmp_path, monkeypatch):
    case_p = _build_diag_case(tmp_path, "PMC300", "train", colors=((1, 2, 3), (4, 5, 6)))
    case_v = _build_diag_case(tmp_path, "PMC306", "validation", doi="10.1234/conflict_k",
                              colors=((5, 15, 25), (35, 45, 55)), use_diag_source=True)
    case_tr = _build_diag_case(tmp_path, "PMC308", "validation", doi="10.1234/other_301",
                               colors=((15, 25, 35), (45, 55, 65)), use_diag_source=True)
    sel_path, bench_path = _make_diag_selection_and_benchmark(tmp_path, [case_p, case_v, case_tr])
    monkeypatch.setattr(diag, "verify_trial_candidates", lambda p: read_json(p))
    monkeypatch.setattr(exp, "verify_trial_candidates", lambda p: read_json(p))
    monkeypatch.setattr(diag, "freeze_queue", lambda *a: [case_p["assignment"]])
    monkeypatch.setattr(diag, "preflight_pmc_document", lambda *a, **k: case_p["preflight"])
    monkeypatch.setattr(diag, "_pmc_licensed_figures", lambda *a, **k: [case_p["record"].model_copy(deep=True)])

    def _make_pair(name, child_case):
        parent = tmp_path / f"parent-{name}"
        child = tmp_path / f"child-{name}"
        diag.run_bone_diagnosis(
            diag.DiagnosisConfig(candidate_manifest=str(sel_path), benchmark_manifest=str(bench_path),
                                 target_cases=4, max_documents=1),
            "synthetic", parent,
            runner_factory=lambda *a: FakeRunner(case_p["response"], case_p["review"], tmp_path / f"pf-{name}"),
        )
        exp_cfg = exp.ExpansionConfig(continue_from=str(parent), candidate_manifest=str(sel_path),
                                      benchmark_manifest=str(bench_path), target_cases=4, max_documents=1)
        monkeypatch.setattr(exp, "continuation_queue", lambda *a, c=child_case: [c["assignment"]])
        monkeypatch.setattr(exp, "preflight_pmc_document", lambda *a, c=child_case, **k: c["preflight"])
        monkeypatch.setattr(exp, "_collect", lambda *a, c=child_case, **k: [c["record"].model_copy(deep=True)])
        exp.expand_bone_diagnosis(
            exp_cfg, "synthetic", child,
            runner_factory=lambda *a, c=child_case: FakeRunner(c["response"], c["review"], tmp_path / f"cf-{name}"),
        )
        return parent, child, exp_cfg

    # Direct seen_documents-only conflict (no preflights/PMC301.json and no pmcid:PMC301 key).
    parent_a, child_a, cfg_a = _make_pair("n2a", case_v)
    pstate_a = diag._load_state(parent_a / "state.json")
    pstate_a["seen_documents"]["doi:10.1234/conflict_k"] = {"pmcid": "PMC301", "split": "test"}
    diag._checkpoint(parent_a / "state.json", pstate_a)
    cstate_a = diag._load_state(child_a / "state.json")
    cstate_a.pop("blocked_documents", None)
    cstate_a.pop("document_groups", None)
    diag._checkpoint(child_a / "state.json", cstate_a)
    _refresh_child_parent_pin(child_a, parent_a)
    (child_a / "report.json").unlink()
    shutil.rmtree(child_a / "dataset")
    with pytest.raises(ValueError, match="Parent original document cross-partition conflict"):
        exp.expand_bone_diagnosis(
            cfg_a, "synthetic", child_a, resume=True,
            runner_factory=lambda *a: FakeRunner(case_v["response"], case_v["review"], tmp_path / "cf-n2a"),
        )

    # Transitive conflict closed only via inherited_documents owner links:
    # parent has conflict_k -> PMC301/test and other_301 -> PMC301/validation;
    # child accepts PMC308 (other_301) and records conflict_k -> PMC999/validation.
    parent_b, child_b, cfg_b = _make_pair("n2b", case_tr)
    pstate_b = diag._load_state(parent_b / "state.json")
    pstate_b["seen_documents"]["doi:10.1234/conflict_k"] = {"pmcid": "PMC301", "split": "test"}
    pstate_b["seen_documents"]["doi:10.1234/other_301"] = {"pmcid": "PMC301", "split": "validation"}
    diag._checkpoint(parent_b / "state.json", pstate_b)
    cstate_b = diag._load_state(child_b / "state.json")
    cstate_b["seen_documents"]["doi:10.1234/conflict_k"] = {"pmcid": "PMC999", "split": "validation"}
    cstate_b.pop("blocked_documents", None)
    cstate_b.pop("document_groups", None)
    diag._checkpoint(child_b / "state.json", cstate_b)
    _refresh_child_parent_pin(child_b, parent_b)
    (child_b / "report.json").unlink()
    shutil.rmtree(child_b / "dataset")
    with pytest.raises(ValueError, match="Parent original document cross-partition conflict"):
        exp.expand_bone_diagnosis(
            cfg_b, "synthetic", child_b, resume=True,
            runner_factory=lambda *a: FakeRunner(case_tr["response"], case_tr["review"], tmp_path / "cf-n2b"),
        )


def test_iter5_n3_conflicting_duplicate_outcome_splits_rejected(tmp_path, monkeypatch):
    # bone_diagnosis resume: duplicate pmcid with conflicting splits fails closed; same-split retry passes.
    ca = _build_diag_case(tmp_path, "PMC271", "train", doi="10.1234/t1", colors=((10, 20, 30), (11, 20, 30)))
    cb = _build_diag_case(tmp_path, "PMC277", "train", doi="10.1234/t1", colors=((20, 30, 40), (21, 30, 40)))
    sel_path, bench_path = _make_diag_selection_and_benchmark(tmp_path, [ca, cb])
    monkeypatch.setattr(diag, "verify_trial_candidates", lambda p: read_json(p))
    monkeypatch.setattr(diag, "freeze_queue", lambda *a: [ca["assignment"]])
    monkeypatch.setattr(diag, "preflight_pmc_document", lambda *a, **k: ca["preflight"])
    monkeypatch.setattr(diag, "_pmc_licensed_figures", lambda *a, **k: [ca["record"].model_copy(deep=True)])
    run_dir = tmp_path / "run-n3"
    cfg = diag.DiagnosisConfig(candidate_manifest=str(sel_path), benchmark_manifest=str(bench_path),
                               target_cases=4, max_documents=1)
    diag.run_bone_diagnosis(cfg, "synthetic", run_dir,
                            runner_factory=lambda *a: FakeRunner(ca["response"], ca["review"], tmp_path / "fake-n3"))
    base_state = diag._load_state(run_dir / "state.json")
    write_json(run_dir / "preflights/PMC277.json", cb["preflight"])

    bad_state = copy.deepcopy(base_state)
    bad_state["outcomes"].extend([
        {"pmcid": "PMC277", "split": "test", "status": "rejected"},
        {"pmcid": "PMC277", "split": "train", "status": "skipped"},
    ])
    diag._checkpoint(run_dir / "state.json", bad_state)
    (run_dir / "report.json").unlink()
    shutil.rmtree(run_dir / "dataset")
    with pytest.raises(ValueError, match="Conflicting outcome partitions"):
        diag.run_bone_diagnosis(cfg, "synthetic", run_dir, resume=True,
                                runner_factory=lambda *a: FakeRunner(ca["response"], ca["review"], tmp_path / "fake-n3"))

    same_state = copy.deepcopy(base_state)
    same_state["outcomes"].extend([
        {"pmcid": "PMC277", "split": "train", "status": "rejected"},
        {"pmcid": "PMC277", "split": "train", "status": "skipped"},
    ])
    diag._checkpoint(run_dir / "state.json", same_state)
    resumed = diag.run_bone_diagnosis(cfg, "synthetic", run_dir, resume=True,
                                      runner_factory=lambda *a: FakeRunner(ca["response"], ca["review"], tmp_path / "fake-n3"))
    assert resumed["accepted_cases"] == 1

    # bone_diagnosis_expansion prior_state: duplicate pmcid with conflicting splits fails closed; same-split passes.
    parent = tmp_path / "parent-n3"
    cv = _build_diag_case(tmp_path, "PMC306", "validation", doi="10.1234/ok2", colors=((30, 40, 50), (31, 40, 50)))
    cdup = _build_diag_case(tmp_path, "PMC888", "validation", doi="10.1234/ok2", colors=((40, 50, 60), (41, 50, 60)))
    write_json(parent / "preflights/PMC306.json", cv["preflight"])
    write_json(parent / "preflights/PMC888.json", cdup["preflight"])
    p_accepted = [{"case_id": "cv", "split": "validation", "document_keys": ["pmcid:PMC306", "doi:10.1234/ok2"],
                   "record": cv["record"].model_dump(mode="json")}]
    diag._checkpoint(parent / "state.json", {
        "accepted": p_accepted,
        "outcomes": [
            {"pmcid": "PMC306", "split": "validation", "status": "accepted"},
            {"pmcid": "PMC888", "split": "test", "status": "rejected"},
            {"pmcid": "PMC888", "split": "validation", "status": "skipped"},
        ],
    })
    with pytest.raises(ValueError, match="Conflicting outcome partitions"):
        exp.prior_state([parent])

    diag._checkpoint(parent / "state.json", {
        "accepted": p_accepted,
        "outcomes": [
            {"pmcid": "PMC306", "split": "validation", "status": "accepted"},
            {"pmcid": "PMC888", "split": "validation", "status": "rejected"},
            {"pmcid": "PMC888", "split": "validation", "status": "skipped"},
        ],
    })
    cases, *_ = exp.prior_state([parent])
    assert len(cases) == 1


def test_iter5_n4_rrg_history_normalizes_uppercase_whitespace_manifest_hash(tmp_path, monkeypatch):
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location(
        "build_bone_rrg_ct_training_n4",
        Path(scripts_dir) / "build_bone_rrg_ct_training.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    datasets = tmp_path / "datasets"; runs = tmp_path / "runs"; runs.mkdir()
    holdout = datasets / "benchmarks/bone-rrg-3d-holdout-v2"; holdout.mkdir(parents=True)
    write_json(holdout / "manifest.json", {"artifacts": {}})
    meta = tmp_path / "meta.csv"; meta.write_text("synthetic")
    publish = tmp_path / "publish"; publish.mkdir()
    vol_path = publish / "vol.nii.gz"
    vol_path.write_bytes(b"SYNTHETIC_DENIED_VOLUME_N4")
    real_sha = sha(vol_path)
    other_pkg = datasets / "benchmarks/dolchid-rrg-cbct-holdout-v1"; other_pkg.mkdir(parents=True)
    (other_pkg / "test.jsonl").write_text(jsonl([{
        "sample_id": "h1", "patient_id": "CancerVerse:p-blk", "exam_id": "study-blk",
        "split": "test", "image": "images/x.png",
    }]))
    write_json(other_pkg / "manifest.json",
               {"artifacts": {"images/x.png": {"sha256": f"  {real_sha.upper()}\n"}}})
    write_json(datasets / "catalog.json", {"assets": [
        {"path": "benchmarks/dolchid-rrg-cbct-holdout-v1", "splits": {"test": 1}},
    ]})

    hist = rrg_history.index(datasets, runs)
    assert hist["image_uses"][real_sha] == ["test"]
    assert real_sha in rrg_history.excluded_images(hist, "train")

    selected_exam = {
        "study_id": "study-ok", "source_patient_group": "p-ok", "report": "Findings: Normal.\nImpression: Normal.",
        "report_sha256": mod.text_pin("Findings: Normal.\nImpression: Normal."), "source_volumes": [{"phase": None}],
    }
    monkeypatch.setattr(mod, "source_pool", lambda *a, **k: ([], set(), set(), set(), {"p": "1"}))
    monkeypatch.setattr(mod, "negative_candidates", lambda _m, _k, deny, held: ([selected_exam], 1))
    monkeypatch.setattr(mod, "evidence", lambda src: (["Normal."], "Normal.", "neg", []))
    monkeypatch.setattr(mod, "isolated", lambda text: ("Normal.", "Normal."))
    monkeypatch.setattr(mod, "phase_order", lambda *a: [])
    write_json(publish / "receipt.json", {"study_id": "study-ok", "volumes": {}})
    (publish / "train.jsonl").write_text(jsonl([{
        "exam_id": "study-ok", "patient_id": "CancerVerse:p-ok",
        "findings": "Normal.", "impression": "Normal.", "images": ["vol.nii.gz"],
    }]))
    (publish / "clinical_evidence.jsonl").write_text(jsonl([{
        "exam_id": "study-ok", "publisher_report": selected_exam["report"],
        "report_sha256": selected_exam["report_sha256"], "supported_quotes": ["Normal."],
    }]))

    def _rehash(claimed_sha):
        (publish / "labels.jsonl").write_text(jsonl([{
            "exam_id": "study-ok", "source_receipt": "receipt.json",
            "volumes": [{"path": "vol.nii.gz", "sha256": claimed_sha, "phase": None}],
        }]))
        files = {p.relative_to(publish).as_posix(): sha(p) for p in publish.rglob("*") if p.is_file() and p.name != "manifest.json"}
        write_json(publish / "manifest.json", {
            "version": mod.VERSION, "parents": {"p": "1"}, "frozen_holdout_sha256": sha(holdout / "manifest.json"), "files": files,
        })
        write_json(publish.with_suffix(".validation.json"), {"splits": {"train": 1}, "manifest_sha256": sha(publish / "manifest.json")})

    _rehash(real_sha)
    with pytest.raises(ValueError, match="denied image hash"):
        mod.verify(publish, datasets, meta, run_root=runs)

    # Non-denied volume remains accepted cleanly.
    vol_path.write_bytes(b"SYNTHETIC_ALLOWED_VOLUME_N4")
    _rehash(sha(vol_path))
    res = mod.verify(publish, datasets, meta, run_root=runs)
    assert res["status"] == "passed" and res["ct_exams_replayed"] == 1
