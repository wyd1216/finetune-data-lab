"""Synthetic whole-figure gate cases; no real source text or medical truth."""
import copy
import hashlib
import json

import pytest

from finetune_data_lab.case_evidence import (
    SINGLE_MODALITY_CASE_LINKAGE_VERSION, assemble_single_case, figure_modality,
)
from finetune_data_lab.figure_gate import (
    WHOLE_FIGURE_GATE_RULES_SHA256, WHOLE_FIGURE_GATE_VERSION,
    build_figure_gate_receipt, eligible_figure_image_indices,
    figure_gate_contract, inspect_figure_caption, safe_figure_modality,
    verify_figure_gate_receipt,
)
from test_case_evidence import XML_URL, records, xml


@pytest.mark.parametrize("caption", [
    "MRI (A); macroscopy of the mass (B).",
    "MRI (A); macroscopic specimen (B).",
    "MRI (A); gross specimen (B).",
    "MRI (A); gross section (B).",
    "MRI (A); H&E staining (B).",
    "MRI (A); H & E (B).",
    "MRI (A); H/E stain (B).",
    "MRI (A); H. E. stain (B).",
    "MRI (A); H.E. (B).",
    "MRI (A); H E staining (B).",
    "MRI (A); eosin staining (B).",
    "MRI (A); eosin-stained section (B).",
    "MRI (A); no histology available, B shows eosin staining.",
    "MRI (A); haematoxylin and eosin staining (B).",
    "MRI (A); hematoxylin-eosin staining (B).",
    "MRI (A); microscopy (B).",
    "MRI (A); microscopic appearance (B).",
    "MRI (A); immunohistochemistry (B).",
    "CT (A); immunostaining (B).",
    "Radiograph (A); histology (B).",
    "MRI (A); photomicrograph (B).",
    "Radiograph (A); clinical photograph (B).",
    "PET/CT shows uptake.",
    "MRI and CT show a mass.",
    "No histology available (B); MRI (A).",
    "MRI (A); no histology available. Histology panel (B).",
    "MRI (A); no histology available for panel B.",
    "MRI (A); no histology available, H&E stain (B).",
    "MRI (A); no histology available, macroscopy (B).",
])
def test_rejects_entire_mixed_or_unsupported_original_figure(caption):
    assert safe_figure_modality(caption) is None
    assert inspect_figure_caption(caption)["eligible"] is False


@pytest.mark.parametrize("caption,modality", [
    ("MRI shows a lesion.", "MRI"),
    ("MRI (A, B, C) shows the same mass in three planes.", "MRI"),
    ("CT obtained before biopsy shows cortical thinning.", "CT"),
    ("Before biopsy MRI showed a mass.", "MRI"),
    ("MRI shows a lesion; no histology available.", "MRI"),
    ("No histology was available. MRI shows a lesion.", "MRI"),
    ("No histopathology is available, CT shows a lesion.", "CT"),
    ("Radiograph shows a lesion without a biopsy diagnosis.", "XR"),
    ("Radiograph shows the lesion as previously shown on CT.", "XR"),
    ("MRI shows the lesion. Biopsy later established the diagnosis.", "MRI"),
    ("MRI depicts the lesion in a case of eosinophilic granuloma.", "MRI"),
])
def test_retains_supported_figures_and_does_not_treat_biopsy_word_as_panel(caption, modality):
    assert safe_figure_modality(caption) == modality


@pytest.mark.parametrize("caption", ["", "   ", None, 1, "Image of a lesion."])
def test_unknown_or_invalid_caption_does_not_qualify(caption):
    assert safe_figure_modality(caption) is None


def make_case(caption="MRI (A); macroscopy (B); haematoxylin and eosin staining (C)."):
    raw = xml().replace(b"CT shows cortical erosion.", caption.encode())
    rows, issues = assemble_single_case(raw, records(raw), xml_url=XML_URL,
                                       version=SINGLE_MODALITY_CASE_LINKAGE_VERSION)
    assert not issues and len(rows) == 1
    return rows[0], raw


def test_opt_in_gate_blocks_known_gap_without_rewriting_legacy_or_originals():
    caption = "MRI (A); macroscopy (B); haematoxylin and eosin staining (C)."
    # Explicitly retain the historical interpretation; new receipts add a gate.
    assert figure_modality(caption) == "MRI"
    record, raw = make_case(caption)
    before = record.model_dump(mode="json")
    receipt = build_figure_gate_receipt(record, article_xml=raw)
    assert record.model_dump(mode="json") == before
    assert receipt["version"] == WHOLE_FIGURE_GATE_VERSION
    assert receipt["rules_sha256"] == WHOLE_FIGURE_GATE_RULES_SHA256
    assert receipt["case_linkage_sha256"] == record.metadata["case_linkage"]["linkage_sha256"]
    assert receipt["clinical_truth_validated"] is False
    assert receipt["eligible_image_indices"] == [0]
    mixed = receipt["figure_receipts"][1]
    assert mixed["image_indices"] == [1] and mixed["eligible"] is False
    assert mixed["reason"] == "unsupported_explicit_figure_content"
    assert {s["rule_id"] for s in mixed["unsupported_signals"]} == {
        "macroscopic_content", "haematoxylin_stain", "eosin_stain"}
    for signal in mixed["unsupported_signals"]:
        a, b = signal["span"]
        assert caption[a:b] == signal["text"]
    verify_figure_gate_receipt(record, receipt, article_xml=raw)
    assert eligible_figure_image_indices(record, receipt) == [0]


def rehash_receipt(receipt):
    receipt["receipt_sha256"] = hashlib.sha256(json.dumps(
        {k: v for k, v in receipt.items() if k != "receipt_sha256"},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


@pytest.mark.parametrize("mutation", [
    lambda r: r.update(eligible_image_indices=[0, 1]),
    lambda r: r["figure_receipts"][1].update(eligible=True, reason="one_supported_caption_modality"),
    lambda r: r["figure_receipts"][1].update(unsupported_signals=[]),
    lambda r: r["figure_receipts"][1].update(caption_sha256="0" * 64),
    lambda r: r["figure_receipts"][1].update(image_indices=[0]),
    lambda r: r["figure_receipts"][1].update(image_sha256=["0" * 64]),
    lambda r: r.update(case_linkage_sha256="0" * 64),
    lambda r: r.update(rules_sha256="0" * 64),
    lambda r: r.update(schema_sha256="0" * 64),
    lambda r: r.update(source_id="synthetic:another-source"),
    lambda r: r.update(clinical_truth_validated=True),
])
def test_rehashed_fabricated_decisions_bindings_and_rules_are_rejected(mutation):
    record, _ = make_case()
    receipt = copy.deepcopy(build_figure_gate_receipt(record))
    mutation(receipt)
    rehash_receipt(receipt)
    with pytest.raises(ValueError, match="disagrees with source evidence"):
        eligible_figure_image_indices(record, receipt)


def test_version_cannot_be_relabelled_and_missing_linkage_is_rejected():
    record, _ = make_case()
    with pytest.raises(ValueError, match="unsupported whole-figure gate version"):
        build_figure_gate_receipt(record, version="whole-figure-radiology-2")
    receipt = build_figure_gate_receipt(record)
    receipt["version"] = "whole-figure-radiology-2"
    rehash_receipt(receipt)
    with pytest.raises(ValueError, match="unsupported whole-figure gate version"):
        verify_figure_gate_receipt(record, receipt)
    with pytest.raises(ValueError, match="object"):
        verify_figure_gate_receipt(record, None)
    unlinked = records(xml())[0]
    with pytest.raises(ValueError, match="validated case linkage"):
        build_figure_gate_receipt(unlinked)


def test_absence_mask_keeps_exact_original_offsets_and_does_not_hide_later_panel():
    caption = "MRI (A); no histology available. Macroscopy (B)."
    result = inspect_figure_caption(caption)
    assert result["eligible"] is False
    assert len(result["ignored_background"]) == 1
    ignored = result["ignored_background"][0]
    assert caption[slice(*ignored["span"])] == ignored["text"] == "no histology available"
    signal = result["unsupported_signals"][0]
    assert caption[slice(*signal["span"])] == signal["text"] == "Macroscopy"


def test_all_graphics_of_one_rejected_figure_are_blocked_without_reindexing():
    raw = xml(figures=2).replace(b"CT shows cortical erosion.", b"MRI (A); macroscopy (B).")
    raw = raw.replace(b'<graphic href="image2"/>',
                      b'<graphic href="image2"/><graphic href="image3"/>')
    inputs = records(raw)
    extra = records(xml(figures=3))[2]
    inputs[1].images.extend(extra.images)
    inputs[1].metadata["image_urls"].extend(extra.metadata["image_urls"])
    inputs[1].metadata["image_provenance"].extend(extra.metadata["image_provenance"])
    output, issues = assemble_single_case(raw, inputs, xml_url=XML_URL,
                                         version=SINGLE_MODALITY_CASE_LINKAGE_VERSION)
    assert not issues and len(output) == 1
    record = output[0]
    before = record.model_dump(mode="json")
    receipt = build_figure_gate_receipt(record)
    assert [r["image_indices"] for r in receipt["figure_receipts"]] == [[0], [1, 2]]
    assert sum(len(r["image_indices"]) for r in receipt["figure_receipts"]) == len(record.images)
    assert receipt["eligible_image_indices"] == [0]
    assert len(record.images) == 3 and record.model_dump(mode="json") == before


def test_run_contract_binds_schema_rules_and_both_implementations():
    from pathlib import Path
    import finetune_data_lab.case_evidence as legacy
    import finetune_data_lab.figure_gate as gate

    contract = figure_gate_contract()
    assert contract["version"] == WHOLE_FIGURE_GATE_VERSION
    assert contract["rules_sha256"] == WHOLE_FIGURE_GATE_RULES_SHA256
    assert contract["implementation_sha256"] == hashlib.sha256(Path(gate.__file__).read_bytes()).hexdigest()
    assert contract["legacy_case_evidence_sha256"] == hashlib.sha256(Path(legacy.__file__).read_bytes()).hexdigest()
    assert all(len(value) == 64 for name, value in contract.items() if name.endswith("sha256"))
    with pytest.raises(ValueError, match="unsupported whole-figure gate version"):
        figure_gate_contract(version="whole-figure-radiology-2")
