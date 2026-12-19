"""Synthetic source-stage tests; no medical reference labels or model calls."""
import copy
import hashlib
import json

import pytest

from finetune_data_lab.case_phase import (
    CASE_PHASE_VERSION, LEGACY_CASE_PHASE_VERSION, LEGACY_PHASE_RULES_SHA256,
    PHASE_RULES_SHA256, PHASE_RULES_SHA256_BY_VERSION,
    build_phase_receipt, eligible_image_indices, verify_phase_receipt,
)
from test_case_evidence import assemble, legacy_record, rehash, xml


def case(caption="CT shows cortical erosion.", paragraph=None):
    raw = xml(paragraph=paragraph).replace(b"CT shows cortical erosion.", caption.encode())
    rows, issues = assemble(raw)
    assert rows, issues
    return rows[0]


def resign(receipt):
    receipt["receipt_sha256"] = hashlib.sha256(json.dumps(
        {k: v for k, v in receipt.items() if k != "receipt_sha256"},
        ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def test_unknown_is_retained_explicitly_not_turned_into_pre_treatment():
    record = case()
    before = record.model_dump(mode="json")
    receipt = build_phase_receipt(record)
    assert receipt["version"] == CASE_PHASE_VERSION
    assert [f["status"] for f in receipt["figure_receipts"]] == ["unknown", "unknown"]
    assert eligible_image_indices(record, receipt) == [0, 1]
    assert eligible_image_indices(record, receipt, "strict_pre_treatment") == []
    assert receipt["same_encounter"] == "not_established"
    assert receipt["clinical_truth_validated"] is False
    assert record.model_dump(mode="json") == before


@pytest.mark.parametrize(("caption", "status"), [
    ("CT-guided biopsy with the biopsy needle.", "procedural"),
    ("Intraoperative CT of the reconstruction.", "intraoperative"),
    ("Postoperative CT shows fixation.", "postoperative"),
    ("CT after surgery shows fixation.", "postoperative"),
    ("At one-year follow-up, CT shows fixation.", "followup"),
    ("Follow-up CT after surgery.", "followup"),
    ("CT images taken ten years ago.", "historical"),
    ("CT images taken A ten years ago and B at the first visit.", "mixed"),
    ("Preoperative CT (A). Postoperative CT (B).", "mixed"),
])
def test_explicit_excluded_phase_quarantines_entire_figure(caption, status):
    record = case(caption)
    receipt = build_phase_receipt(record)
    figure = receipt["figure_receipts"][1]
    assert figure["status"] == status
    assert eligible_image_indices(record, receipt) == [0]
    assert figure["image_indices"] == [1]
    assert figure["policy_eligibility"]["exclude_explicit_non_diagnostic"] is False


@pytest.mark.parametrize("caption", [
    "CT image in the current examination.",
    "CT shows a lesion first noted ten years ago.",
    "Pre- and post-contrast CT images.",
    "To evaluate recurrent disease, CT was obtained.",
])
def test_context_duration_purpose_and_contrast_do_not_invent_treatment_stage(caption):
    record = case(caption)
    receipt = build_phase_receipt(record)
    assert receipt["figure_receipts"][1]["status"] == "unknown"
    assert eligible_image_indices(record, receipt) == [0, 1]
    assert eligible_image_indices(record, receipt, "strict_pre_treatment") == []


def test_whole_figure_explicit_pretreatment_is_required_for_strict_policy():
    record = case("Preoperative CT. (A) Axial view. (B) Coronal view.")
    receipt = build_phase_receipt(record)
    assert receipt["figure_receipts"][1]["status"] == "diagnostic"
    assert eligible_image_indices(record, receipt, "strict_pre_treatment") == [1]
    record = case("Preoperative CT (A). Another CT image (B).")
    receipt = build_phase_receipt(record)
    assert receipt["figure_receipts"][1]["status"] == "unknown"
    assert eligible_image_indices(record, receipt, "strict_pre_treatment") == []


def test_precisely_bound_body_sentence_can_supply_phase_without_propagating_paragraph():
    paragraph = ('Radiographs show the lesion (<xref ref-type="fig" rid="F1">Fig. 1</xref>). '
                 'Postoperative CT shows fixation (<xref ref-type="fig" rid="F2">Fig. 2</xref>).')
    record = case(paragraph=paragraph)
    receipt = build_phase_receipt(record)
    assert [f["status"] for f in receipt["figure_receipts"]] == ["unknown", "postoperative"]
    scope = receipt["figure_receipts"][1]["xref_scopes"][0]
    assert scope["phase_signals_used"] is True
    para = next(p for p in record.metadata["case_linkage"]["reference_only_paragraphs"]
                if p["locator"] == scope["paragraph_locator"])
    assert para["text"][slice(*scope["sentence_span"])] == scope["text"]
    for signal in receipt["figure_receipts"][1]["signals"]:
        if signal["origin"] == "xref_body_sentence":
            assert para["text"][slice(*signal["span"])] == signal["text"]
    assert eligible_image_indices(record, receipt) == [0]


def test_body_pretreatment_whole_figure_and_panel_only_are_distinguished():
    whole = ('XR (<xref ref-type="fig" rid="F1">Fig. 1</xref>). '
             'Preoperative CT (<xref ref-type="fig" rid="F2">Fig. 2</xref>).')
    record = case(paragraph=whole)
    receipt = build_phase_receipt(record)
    assert eligible_image_indices(record, receipt, "strict_pre_treatment") == [1]
    panel = whole.replace('>Fig. 2</xref>', '>Fig. 2</xref> A')
    record = case(paragraph=panel)
    receipt = build_phase_receipt(record)
    assert receipt["figure_receipts"][1]["status"] == "unknown"
    assert eligible_image_indices(record, receipt, "strict_pre_treatment") == []


def test_caption_body_conflict_is_not_resolved_by_preference():
    paragraph = ('Radiographs (<xref ref-type="fig" rid="F1">Fig. 1</xref>). '
                 'Postoperative CT (<xref ref-type="fig" rid="F2">Fig. 2</xref>).')
    record = case("Preoperative CT shows the lesion.", paragraph)
    receipt = build_phase_receipt(record)
    assert receipt["figure_receipts"][1]["status"] == "conflicted"
    assert eligible_image_indices(record, receipt) == [0]


def test_bare_ambiguous_reference_falls_back_to_caption_with_blind_spot():
    paragraph = ('Postoperative changes in <xref ref-type="fig" rid="F1">image</xref>. '
                 'CT in <xref ref-type="fig" rid="F2">image</xref>.')
    record = case(paragraph=paragraph)
    receipt = build_phase_receipt(record)
    assert [f["status"] for f in receipt["figure_receipts"]] == ["unknown", "unknown"]
    assert all(f["body_scope_blind_spots"] for f in receipt["figure_receipts"])
    assert all(not f["xref_scopes"] for f in receipt["figure_receipts"])


def test_multiple_figures_in_one_sentence_do_not_receive_each_others_phase():
    paragraph = ('Preoperative XR (<xref ref-type="fig" rid="F1">Fig. 1</xref>) '
                 'and postoperative CT (<xref ref-type="fig" rid="F2">Fig. 2</xref>).')
    record = case(paragraph=paragraph)
    receipt = build_phase_receipt(record)
    assert [f["status"] for f in receipt["figure_receipts"]] == ["unknown", "unknown"]
    assert all(not scope["phase_signals_used"] for f in receipt["figure_receipts"] for scope in f["xref_scopes"])
    assert any(s["reason"] == "multiple_figures_in_same_sentence"
               for f in receipt["figure_receipts"] for s in f["body_scope_blind_spots"])


def test_narrative_order_does_not_turn_diagnostic_images_into_pretreatment():
    paragraph = ('CT showed a lesion (<xref ref-type="fig" rid="F2">Fig. 2</xref>). '
                 'Radiographs showed the lesion (<xref ref-type="fig" rid="F1">Fig. 1</xref>). '
                 'The differential was discussed. Therefore a biopsy was performed.')
    record = case(paragraph=paragraph)
    receipt = build_phase_receipt(record)
    assert all(f["status"] == "unknown" for f in receipt["figure_receipts"])


def test_citation_only_sentence_can_bind_exactly_one_previous_sentence():
    paragraph = ('XR shows the lesion (<xref ref-type="fig" rid="F1">Fig. 1</xref>). '
                 'CT was obtained after surgery. (<xref ref-type="fig" rid="F2">Fig. 2</xref>).')
    receipt = build_phase_receipt(case(paragraph=paragraph))
    assert receipt["figure_receipts"][1]["status"] == "postoperative"
    assert "CT was obtained" in receipt["figure_receipts"][1]["xref_scopes"][0]["text"]


@pytest.mark.parametrize("field", ["status", "caption", "signals", "policy_eligibility"])
def test_recomputed_checksum_cannot_hide_changed_derived_decisions(field):
    record = case("Postoperative CT shows fixation.")
    receipt = build_phase_receipt(record)
    changed = copy.deepcopy(receipt)
    figure = changed["figure_receipts"][1]
    figure[field] = {"status": "unknown", "caption": "CT only.",
                     "signals": [], "policy_eligibility": dict.fromkeys(
                         ["exclude_explicit_non_diagnostic", "strict_pre_treatment"], True)}[field]
    resign(changed)
    with pytest.raises(ValueError, match="recomputed"):
        verify_phase_receipt(record, changed)


def test_receipt_is_bound_to_linkage_identity_order_and_rules():
    record = case()
    receipt = build_phase_receipt(record)
    changed = copy.deepcopy(receipt)
    changed["rules_sha256"] = "0" * 64
    resign(changed)
    with pytest.raises(ValueError):
        verify_phase_receipt(record, changed)
    record.images.reverse()
    with pytest.raises(ValueError):
        verify_phase_receipt(record, receipt)


def test_source_text_change_invalidates_old_phase_receipt_even_after_linkage_rehash():
    record = case()
    receipt = build_phase_receipt(record)
    record.metadata["case_linkage"]["reference_only_paragraphs"][0]["text"] += " New source wording."
    rehash(record)
    with pytest.raises(ValueError, match="recomputed"):
        verify_phase_receipt(record, receipt)


def test_legacy_case_receipt_remains_unmodified_and_uses_caption_fallback():
    record = legacy_record(case("Postoperative CT shows fixation."))
    before = record.model_dump(mode="json")
    receipt = build_phase_receipt(record)
    assert receipt["case_linkage_version"] == "pmc-single-case-1"
    assert receipt["figure_receipts"][1]["status"] == "postoperative"
    assert receipt["figure_receipts"][0]["body_scope_blind_spots"][0]["reason"] == "legacy_linkage_has_no_exact_xref_receipts"
    assert record.model_dump(mode="json") == before


def test_portable_image_paths_do_not_change_phase_receipt():
    record = case()
    receipt = build_phase_receipt(record)
    for image in record.images:
        image.path = f"images/{image.sha256}.png"
    assert build_phase_receipt(record) == receipt
    verify_phase_receipt(record, receipt)
    with pytest.raises(ValueError, match="unsupported"):
        eligible_image_indices(record, receipt, "invented")


def test_repeated_same_figure_citations_keep_their_distinct_phase_sentences():
    paragraph = ('Preoperative CT (<xref ref-type="fig" rid="F2">Fig. 2</xref> A). '
                 'Postoperative CT (<xref ref-type="fig" rid="F2">Fig. 2</xref> B). '
                 'Radiographs (<xref ref-type="fig" rid="F1">Fig. 1</xref>).')
    record = case(paragraph=paragraph)
    receipt = build_phase_receipt(record)
    figure = receipt["figure_receipts"][1]
    assert figure["status"] == "mixed"
    assert len(figure["xref_scopes"]) == 2
    assert figure["xref_scopes"][0]["xref_span"] != figure["xref_scopes"][1]["xref_span"]
    assert eligible_image_indices(record, receipt) == [0]


def test_unreceipted_duplicate_text_citation_is_not_guessed_as_the_right_one():
    paragraph = ('Postoperative CT is described in Fig. 2. '
                 'Current CT (<xref ref-type="fig" rid="F2">Fig. 2</xref>). '
                 'XR (<xref ref-type="fig" rid="F1">Fig. 1</xref>).')
    receipt = build_phase_receipt(case(paragraph=paragraph))
    assert receipt["figure_receipts"][1]["status"] == "unknown"
    assert receipt["figure_receipts"][1]["body_scope_blind_spots"]


def test_json_boolean_is_not_an_integer_image_index_even_when_python_equality_agrees():
    record = case()
    receipt = build_phase_receipt(record)
    receipt["policy_image_indices"]["exclude_explicit_non_diagnostic"][0] = False
    resign(receipt)
    with pytest.raises(ValueError, match="recomputed"):
        verify_phase_receipt(record, receipt)


def biopsy_body(procedure):
    return ('Radiographs show the lesion (<xref ref-type="fig" rid="F1">Fig. 1</xref>). '
            f'{procedure} (<xref ref-type="fig" rid="F2">Fig. 2</xref>).')


def test_source_reproduction_guided_bone_biopsy_is_procedural_only_in_v2():
    # Minimal literal wording from the observed parser defect, in synthetic JATS.
    record = case(paragraph=biopsy_body(
        "The patient underwent a CT-guided bone biopsy to confirm the diagnosis"))
    old = build_phase_receipt(record, version=LEGACY_CASE_PHASE_VERSION)
    assert old["figure_receipts"][1]["status"] == "unknown"
    assert eligible_image_indices(record, old) == [0, 1]
    current = build_phase_receipt(record)
    assert current["version"] == "pmc-case-phase-2"
    assert current["figure_receipts"][1]["status"] == "procedural"
    assert eligible_image_indices(record, current) == [0]
    signals = current["figure_receipts"][1]["signals"]
    assert [s["text"] for s in signals if s["rule_id"] == "biopsy"] == ["CT-guided bone biopsy"]
    assert all(s["origin"] == "xref_body_sentence" for s in signals)
    assert current["figure_receipts"][1]["xref_scopes"] == old["figure_receipts"][1]["xref_scopes"]
    for signal in signals:
        source = next(p["text"] for p in record.metadata["case_linkage"]["reference_only_paragraphs"]
                      if p["locator"] == signal["locator"])
        assert source[slice(*signal["span"])] == signal["text"]
    verify_phase_receipt(record, old)
    verify_phase_receipt(record, current)


@pytest.mark.parametrize("procedure", [
    "CT-guided bone biopsy", "CT guided core biopsy", "CT-guided core needle biopsy",
    "CT-guided core-needle bone biopsy", "CT-guided bone core-needle biopsy",
    "MRI-guided needle biopsy", "Image-guided bone biopsy",
])
def test_bounded_guided_biopsy_modifiers_exclude_procedure_figures(procedure):
    record = case(procedure + (" on CT" if procedure.startswith("Image") else "")
                  + " showing the needle position.")
    receipt = build_phase_receipt(record)
    assert receipt["figure_receipts"][1]["status"] == "procedural"
    assert eligible_image_indices(record, receipt) == [0]


@pytest.mark.parametrize("procedure", [
    "biopsy", "bone biopsy", "the biopsy", "the CT-guided bone biopsy",
    "a CT-guided core needle biopsy", "an image-guided bone biopsy",
])
def test_diagnostic_ct_before_biopsy_does_not_become_procedure(procedure):
    sentence = f"Diagnostic CT was obtained before {procedure}"
    record = case(paragraph=biopsy_body(sentence))
    receipt = build_phase_receipt(record)
    figure = receipt["figure_receipts"][1]
    assert figure["status"] == "diagnostic"
    assert figure["phase_labels"] == ["pre_treatment"]
    assert eligible_image_indices(record, receipt) == [0, 1]
    # A caption timing statement alone does not establish whole-figure timing.
    caption_record = case(sentence + ".")
    caption_receipt = build_phase_receipt(caption_record)
    assert caption_receipt["figure_receipts"][1]["status"] == "unknown"
    assert eligible_image_indices(caption_record, caption_receipt) == [0, 1]


def test_before_biopsy_phrase_does_not_hide_an_independent_procedure_signal():
    record = case("CT before a CT-guided bone biopsy (A). CT-guided core biopsy (B).")
    receipt = build_phase_receipt(record)
    figure = receipt["figure_receipts"][1]
    assert figure["status"] == "mixed"
    assert [s["text"] for s in figure["signals"] if s["rule_id"] == "biopsy"] == ["CT-guided core biopsy"]
    assert eligible_image_indices(record, receipt) == [0]


def test_biopsy_in_a_later_sentence_does_not_reclassify_diagnostic_ct():
    record = case(paragraph=biopsy_body("Diagnostic CT shows the lesion")
                  + " The patient then underwent a CT-guided bone biopsy.")
    receipt = build_phase_receipt(record)
    assert receipt["figure_receipts"][1]["status"] == "unknown"
    assert eligible_image_indices(record, receipt) == [0, 1]


def test_v1_rules_and_complete_receipt_hashes_remain_frozen():
    assert PHASE_RULES_SHA256 == LEGACY_PHASE_RULES_SHA256 == (
        "5e653cf2a09653318b7927c3e53535261708ca37b1e816a04c88cbb5bda0ba8f")
    assert PHASE_RULES_SHA256_BY_VERSION[LEGACY_CASE_PHASE_VERSION] == PHASE_RULES_SHA256
    assert PHASE_RULES_SHA256_BY_VERSION[CASE_PHASE_VERSION] != PHASE_RULES_SHA256
    records = [case(), case("CT-guided biopsy with the biopsy needle."),
               case(paragraph=biopsy_body(
                   "The patient underwent a CT-guided bone biopsy to confirm the diagnosis"))]
    expected = [
        "d30d303ed2369b563c5378787cde77550ef7e02a94b84a4f666967c1542f5c27",
        "0eaecf1ee7f9e3d5f77d48360c8490d15f26e5c1c3b262222a300fe6ae899ec8",
        "32e4de48f0d32365ae7b25cef2cf41ba4fa8cf8f3aa1dea2d259b9e620df41e9",
    ]
    for record, checksum in zip(records, expected, strict=True):
        receipt = build_phase_receipt(record, version=LEGACY_CASE_PHASE_VERSION)
        assert receipt["receipt_sha256"] == checksum
        verify_phase_receipt(record, receipt)


def test_old_receipt_cannot_be_upgraded_by_changing_version_and_checksums():
    record = case("CT-guided bone biopsy.")
    receipt = build_phase_receipt(record, version=LEGACY_CASE_PHASE_VERSION)
    receipt["version"] = CASE_PHASE_VERSION
    receipt["rules_sha256"] = PHASE_RULES_SHA256_BY_VERSION[CASE_PHASE_VERSION]
    resign(receipt)
    with pytest.raises(ValueError, match="recomputed"):
        verify_phase_receipt(record, receipt)


@pytest.mark.parametrize("version", [None, True, [], {}, "pmc-case-phase-0", "pmc-case-phase-4"])
def test_unknown_or_malformed_phase_versions_fail_closed(version):
    record = case()
    receipt = build_phase_receipt(record)
    receipt["version"] = version
    resign(receipt)
    with pytest.raises(ValueError, match="unsupported"):
        verify_phase_receipt(record, receipt)
    with pytest.raises(ValueError, match="unsupported"):
        build_phase_receipt(record, version=version)
