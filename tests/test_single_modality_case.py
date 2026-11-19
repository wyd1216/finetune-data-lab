"""Synthetic opt-in source linkage; no patient or medical validation claims."""
import copy

import pytest

from finetune_data_lab.case_evidence import (
    CASE_LINKAGE_VERSION, SINGLE_MODALITY_CASE_LINKAGE_VERSION,
    assemble_single_case, inspect_single_case, verify_case_linkage,
)
from test_case_evidence import XML_URL, records, rehash, xml


def assemble_v4(raw, inputs=None):
    return assemble_single_case(raw, records(raw) if inputs is None else inputs,
                                xml_url=XML_URL, version=SINGLE_MODALITY_CASE_LINKAGE_VERSION)


@pytest.mark.parametrize("caption,modality", [
    ("Radiograph shows a lucent lesion.", "XR"),
    ("CT shows cortical erosion.", "CT"),
    ("MRI shows an abnormal signal focus.", "MRI"),
])
def test_single_figure_explicit_opt_in_retains_original_bindings(caption, modality):
    raw = xml(figures=1).replace(b"X-ray of the knee shows a lucent lesion.", caption.encode())
    inputs = records(raw)
    before = [record.model_dump(mode="json") for record in inputs]
    old, _ = assemble_single_case(raw, inputs, xml_url=XML_URL)
    assert not old and CASE_LINKAGE_VERSION == "pmc-single-case-3"
    result, issues = assemble_v4(raw, inputs)
    assert not issues and len(result) == 1
    record = result[0]
    linkage = record.metadata["case_linkage"]
    assert linkage["version"] == SINGLE_MODALITY_CASE_LINKAGE_VERSION
    assert linkage["modalities"] == [modality]
    assert linkage["patient_identity_available"] is False and record.patient_id is None
    assert record.group_id == "pmc:PMC123" and record.evidence == caption
    assert len(record.images) == len(linkage["image_bindings"]) == 1
    assert "Biopsy" not in record.evidence and "21-year-old" not in record.evidence
    assert [item.model_dump(mode="json") for item in inputs] == before
    verify_case_linkage(record)
    verify_case_linkage(record, raw)
    # Rewriting a new receipt's version cannot relax the frozen dual-modality gate.
    record.metadata["case_linkage"]["version"] = CASE_LINKAGE_VERSION
    rehash(record)
    with pytest.raises(ValueError):
        verify_case_linkage(record, raw)


def test_multiple_images_of_same_modality_are_not_asserted_as_multiple_exams():
    raw = xml().replace(b"CT shows cortical erosion.", b"Radiograph shows cortical erosion.")
    result, issues = assemble_v4(raw)
    assert not issues
    linkage = result[0].metadata["case_linkage"]
    assert linkage["modalities"] == ["XR"] and len(result[0].images) == 2
    assert linkage["patient_identity_available"] is False
    assert "study_id" not in linkage and "patient_id" not in linkage
    verify_case_linkage(result[0], raw)


@pytest.mark.parametrize("mutation,reason", [
    (lambda raw: raw.replace(b"A 21-year-old woman", b"A 6-year-old dog"), "nonhuman_case_context"),
    (lambda raw: raw.replace(b"A single-patient imaging report", b"Osteosarcoma in a dog"), "nonhuman_case_context"),
    (lambda raw: raw.replace(b"A 21-year-old woman presented with knee pain.",
                            b"The patient presented with knee pain."), "human_case_context_unconfirmed"),
    (lambda raw: raw.replace(b"A 21-year-old woman presented with knee pain.",
                            b"A 6-year-old female Golden retriever presented with limb pain."), "human_case_context_unconfirmed"),
    (lambda raw: raw.replace(b"Case presentation", b"Results"), "ambiguous_case_sections"),
    (lambda raw: raw.replace(b' rid="F1"', b' rid="missing"'), "invalid_case_figure_reference"),
])
def test_v4_requires_original_human_single_case_context(mutation, reason):
    raw = mutation(xml(figures=1))
    result, issues = assemble_v4(raw)
    assert not result and issues[-1]["reason"] == reason
    with pytest.raises(ValueError):
        inspect_single_case(raw)


@pytest.mark.parametrize("caption", [
    "MRI and CT show a lesion.",
    "Radiograph (A) and histopathology (B) show a lesion.",
    "Clinical photograph (A) and radiograph (B).",
    "Radiograph of the excised specimen.",
    "PET/CT shows uptake.",
    "Photograph of the patient following CT.",
])
def test_v4_never_qualifies_or_crops_unsupported_whole_figure(caption):
    raw = xml(figures=1).replace(b"X-ray of the knee shows a lucent lesion.", caption.encode())
    result, issues = assemble_v4(raw)
    assert not result and issues[0]["reason"] == "case_figure_modality_ambiguous"


def test_v4_unavailable_figure_keeps_explicit_original_omission_and_reference():
    raw = xml()
    result, issues = assemble_v4(raw, records(raw)[:1])
    assert not issues
    record = result[0]
    linkage = record.metadata["case_linkage"]
    assert linkage["omitted_figures"][0]["figure_id"] == "F2"
    assert linkage["omitted_figures"][0]["reason"] == "not_available_from_validated_source_connector"
    assert [item["selected"] for item in linkage["figure_reference_bindings"]] == [True, False]
    assert record.evidence == records(raw)[0].evidence
    assert "CT shows" not in record.evidence
    verify_case_linkage(record, raw)


def test_v4_duplicate_pixels_cannot_count_as_distinct_images():
    raw = xml()
    inputs = records(raw)
    inputs[1].images = copy.deepcopy(inputs[0].images)
    result, issues = assemble_v4(raw, inputs)
    assert not result and issues[-1]["reason"] == "insufficient_or_duplicate_case_images"


def test_v4_does_not_promote_unreferenced_figures_into_a_case():
    raw = xml(figures=1, paragraph="The lesion is described without an image reference.")
    result, issues = assemble_v4(raw)
    assert not result and issues[-1]["reason"] == "insufficient_linked_case_images"


def test_inspection_is_metadata_only_and_preserves_real_reference_identity():
    raw = xml(figures=1)
    document = inspect_single_case(raw)
    assert document["pmcid"] == "PMC123"
    assert document["references"][0]["figure_id"] == "F1"
    assert document["references"][0]["xref_locator"].endswith("/xref[1]")
    assert document["figures"]["F1"]["graphic_hrefs"] == ["image1"]
    assert not {"patient_id", "study_id", "images"}.intersection(document)


def test_v4_graphics_order_is_bound_for_every_original_image():
    raw = xml(figures=1).replace(b'<graphic href="image1"/>',
                                b'<graphic href="image1"/><graphic href="image2"/>')
    inputs = records(raw)
    extra = records(xml())[1]
    inputs[0].images.extend(extra.images)
    inputs[0].metadata["image_urls"].extend(extra.metadata["image_urls"])
    inputs[0].metadata["image_provenance"].extend(extra.metadata["image_provenance"])
    record = assemble_v4(raw, inputs)[0][0]
    assert [item["figure_image_index"] for item in record.metadata["case_linkage"]["image_bindings"]] == [0, 1]
    verify_case_linkage(record, raw)
    record.images.reverse()
    with pytest.raises(ValueError, match="order or binding"):
        verify_case_linkage(record, raw)


def test_original_human_case_text_is_rechecked_after_portable_rehash():
    raw = xml(figures=1)
    record = assemble_v4(raw)[0][0]
    record.metadata["case_linkage"]["reference_only_paragraphs"][0]["text"] = "A 21-year-old man had arm pain."
    rehash(record)
    verify_case_linkage(record)
    with pytest.raises(ValueError, match="original case paragraphs"):
        verify_case_linkage(record, raw)


def test_unknown_version_does_not_silently_select_current_contract():
    raw = xml()
    result, issues = assemble_single_case(raw, records(raw), xml_url=XML_URL, version="pmc-single-case-99")
    assert not result and issues[-1]["reason"] == "unsupported_case_linkage_version"
    with pytest.raises(ValueError, match="Unsupported"):
        inspect_single_case(raw, version="pmc-single-case-99")
