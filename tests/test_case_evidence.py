"""Synthetic JATS evidence only; these tests do not establish medical truth."""
import copy
import hashlib
import json
import xml.etree.ElementTree as ET

import pytest

from finetune_data_lab.case_evidence import CASE_LINKAGE_VERSION, assemble_single_case, figure_modality, verify_case_linkage
from finetune_data_lab.models import EvidenceRecord, ImageRef


XML_URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC123.1/article.xml?md5=receipt"


def sha(value):
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def xml(*, article_type="case-report", title="Case presentation", extra="", figures=2,
        namespace=False, paragraph=None):
    captions = ["X-ray of the knee shows a lucent lesion.", "CT shows cortical erosion.",
                "STIR and T1WI images show surrounding edema."]
    references = " and ".join(f'<xref ref-type="fig" rid="F{i}">{i}</xref>' for i in range(1, figures + 1))
    paragraph = paragraph or f"The lesion is shown in Figures {references}."
    graphic = "".join(
        f'<fig id="F{i}"><caption><p>{captions[(i - 1) % 3]}</p></caption>'
        f'<graphic href="image{i}"/></fig>' for i in range(1, figures + 1)
    )
    ns = ' xmlns="https://example.test/jats"' if namespace else ""
    return (
        f'<article article-type="{article_type}"{ns}><front><article-meta>'
        '<article-id pub-id-type="pmcid">PMC123</article-id><title-group>'
        '<article-title>A single-patient imaging report</article-title></title-group>'
        '</article-meta></front><body><sec><title>Introduction</title><p>Background.</p></sec>'
        f'<sec id="case"><title>{title}</title><p>A 21-year-old woman presented with knee pain.</p>'
        f'<p>{paragraph}</p><p>Biopsy reported a source diagnosis. This is reference evidence only.</p>{extra}{graphic}'
        '</sec><sec><title>Discussion</title><p>Prior literature described two patients.</p></sec></body></article>'
    ).encode()


def records(raw):
    root = ET.fromstring(raw)
    result = []
    for node in root.iter():
        if node.tag.rsplit("}", 1)[-1] != "fig":
            continue
        identifier = node.get("id")
        caption = next(child for child in node if child.tag.rsplit("}", 1)[-1] == "caption")
        source_id = f"PMC123.1:{identifier}"
        number = identifier[1:]
        result.append(EvidenceRecord(
            id="pmc-" + sha(source_id)[:24], source="pmc", source_id=source_id,
            url="https://pmc.ncbi.nlm.nih.gov/articles/PMC123/", license="cc-by-4.0",
            evidence=" ".join(" ".join(caption.itertext()).split()),
            images=[ImageRef(path=f"/synthetic/image{number}.png", sha256=sha(identifier))],
            group_id="pmc:PMC123", metadata={
                "pmcid": "PMC123", "version": "PMC123.1", "figure_id": identifier,
                "xml_url": XML_URL, "global_document_keys": ["pmcid:PMC123"],
                "image_urls": [f"https://pmc-oa-opendata.s3.amazonaws.com/PMC123.1/image{number}.png"],
                "image_provenance": [{"synthetic_fixture": identifier}],
                "original_annotation": "published figure caption",
            },
        ))
    return result


def assemble(raw=None, source_records=None):
    raw = raw or xml()
    return assemble_single_case(raw, source_records if source_records is not None else records(raw), xml_url=XML_URL)


def valid():
    rows, issues = assemble()
    assert not issues
    assert len(rows) == 1
    return rows[0]


def rehash(record):
    link = record.metadata["case_linkage"]
    link["linkage_sha256"] = sha(json.dumps({key: value for key, value in link.items() if key != "linkage_sha256"},
                                          ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def test_single_case_preserves_sources_and_keeps_context_reference_only():
    raw = xml()
    inputs = records(raw)
    before = [row.model_dump(mode="json") for row in inputs]
    rows, issues = assemble(raw, inputs)
    assert not issues and len(rows) == 1
    case = rows[0]
    linkage = case.metadata["case_linkage"]
    assert [row.model_dump(mode="json") for row in inputs] == before
    assert case.id.startswith("pmc-case-") and ":case:" in case.source_id
    assert case.patient_id is None and case.group_id == "pmc:PMC123"
    assert linkage["version"] == CASE_LINKAGE_VERSION
    assert linkage["modalities"] == ["CT", "XR"]
    assert linkage["xml_sha256"] == sha(raw)
    assert linkage["section_locator"] == "/article[1]/body[1]/sec[2]"
    assert linkage["xml_url"] == XML_URL.split("?")[0]
    assert linkage["clinical_truth_validated"] is False
    assert linkage["patient_identity_available"] is False
    assert linkage["training_input_policy"] == "images_and_question_only"
    assert "Biopsy reported" in linkage["reference_only_paragraphs"][2]["text"]
    assert "Biopsy reported" not in case.evidence
    assert "21-year-old" not in case.evidence
    assert len(linkage["selected_paragraphs"]) == 1
    assert len(linkage["reference_only_paragraphs"]) == 3  # Figure caption p elements are excluded.
    assert [row["figure_id"] for row in linkage["image_bindings"]] == ["F1", "F2"]
    assert case.metadata["image_provenance"] == [{"synthetic_fixture": "F1"}, {"synthetic_fixture": "F2"}]
    verify_case_linkage(case, raw)


@pytest.mark.parametrize("namespace", [False, True])
def test_input_order_and_xml_namespaces_do_not_change_image_order(namespace):
    raw = xml(namespace=namespace, figures=3)
    forward, _ = assemble(raw)
    reverse, _ = assemble(raw, list(reversed(records(raw))))
    assert forward[0].model_dump() == reverse[0].model_dump()
    assert forward[0].metadata["case_linkage"]["modalities"] == ["CT", "MRI", "XR"]


def test_nested_figure_captions_do_not_become_case_narrative():
    root = ET.fromstring(xml())
    section = root.findall("./body/sec")[1]
    paragraph = section.findall("p")[1]
    for figure in section.findall("fig"):
        section.remove(figure)
        paragraph.append(figure)
    paragraph[-1].tail = " The original narrative continues after the floating figures."
    raw = ET.tostring(root)
    rows, issues = assemble(raw)
    assert not issues
    linkage = rows[0].metadata["case_linkage"]
    assert len(linkage["reference_only_paragraphs"]) == 3
    narrative = linkage["selected_paragraphs"][0]["text"]
    assert "X-ray of the knee" not in narrative and "CT shows" not in narrative
    assert narrative.endswith("The original narrative continues after the floating figures.")
    assert rows[0].evidence.count("CT shows cortical erosion.") == 1
    verify_case_linkage(rows[0], raw)


@pytest.mark.parametrize("article_type", ["review-article", "research-article", "", "case-series"])
def test_non_case_reports_rejected(article_type):
    rows, issues = assemble(xml(article_type=article_type))
    assert rows == [] and issues[-1]["reason"] == "unsupported_case_article_type"


@pytest.mark.parametrize("extra", [
    "<sec><title>Case report</title><p>Another account.</p></sec>",
    "<p>A second patient underwent MRI.</p>",
    "<p>Two patients were included.</p>",
    "<p>Case 2 had different findings.</p>",
    "<p>A 40-year-old man presented with pain.</p>",
])
def test_ambiguous_multiple_cases_rejected(extra):
    rows, issues = assemble(xml(extra=extra))
    assert rows == []
    assert issues[-1]["reason"] in {"ambiguous_case_sections", "ambiguous_multiple_cases"}


def test_missing_explicit_case_section_rejected():
    rows, issues = assemble(xml(title="Observations"))
    assert not rows and issues[-1]["reason"] == "ambiguous_case_sections"


def test_figures_must_be_linked_by_narrative_xref_not_merely_same_article():
    raw = xml(paragraph='Only Figure <xref ref-type="fig" rid="F1">1</xref> is linked.')
    rows, issues = assemble(raw)
    assert rows == [] and issues[-1]["reason"] == "insufficient_or_duplicate_case_images"


def test_unsupported_reference_in_same_paragraph_is_not_silently_dropped():
    raw = xml()
    rows, issues = assemble(raw, records(raw)[:1])
    assert rows == [] and issues[-1]["reason"] == "insufficient_or_duplicate_case_images"


@pytest.mark.parametrize("caption", ["MRI and CT demonstrate a lesion.", "A clinical photograph.",
                                     "PET/CT shows uptake."])
def test_ambiguous_or_unsupported_figure_modality_is_excluded(caption):
    raw = xml().replace(b"CT shows cortical erosion.", caption.encode())
    rows, issues = assemble(raw)
    assert rows == []
    assert issues[0]["reason"] == "case_figure_modality_ambiguous"


def test_only_one_modality_rejected():
    raw = xml().replace(b"CT shows", b"Radiograph shows")
    rows, issues = assemble(raw)
    assert rows == [] and issues[-1]["reason"] == "insufficient_case_modalities"


@pytest.mark.parametrize("mutation", ["caption", "pmcid", "patient", "source", "url", "version", "license", "split"])
def test_source_figures_cannot_be_reassigned(mutation):
    raw = xml()
    inputs = records(raw)
    if mutation == "caption":
        inputs[1].evidence = "A different report"
    elif mutation == "pmcid":
        inputs[1].metadata["pmcid"] = "PMC999"
    elif mutation == "patient":
        inputs[1].patient_id = "invented"
    elif mutation == "source":
        inputs[1].source = "huggingface"
    elif mutation == "url":
        inputs[1].metadata["xml_url"] = "https://example.test/different.xml"
    elif mutation == "version":
        inputs[1].metadata["version"] = "PMC123.2"
    elif mutation == "license":
        inputs[1].license = "cc0-1.0"
    else:
        inputs[1].split = "test"
    rows, issues = assemble(raw, inputs)
    assert rows == [] and issues[-1]["reason"] == "case_source_mismatch"


def test_repeated_or_too_many_images_rejected():
    raw = xml()
    inputs = records(raw)
    inputs[1].images = copy.deepcopy(inputs[0].images)
    rows, issues = assemble(raw, inputs)
    assert not rows and issues[-1]["reason"] == "insufficient_or_duplicate_case_images"
    rows, issues = assemble(xml(figures=9))
    assert not rows and issues[-1]["reason"] == "insufficient_or_duplicate_case_images"


def test_entity_declarations_rejected_without_external_access():
    raw = b'<!DOCTYPE article [<!ENTITY attack SYSTEM "file:///secret">]>' + xml()
    rows, issues = assemble_single_case(raw, [], xml_url=XML_URL)
    assert not rows and issues[-1]["reason"] == "invalid_case_xml"


def test_figure_record_identity_and_graphic_url_must_match_original():
    raw = xml()
    inputs = records(raw)
    inputs[1].metadata["image_urls"] = ["https://example.test/wrong-image.png"]
    rows, issues = assemble(raw, inputs)
    assert not rows and "graphic-to-image" in issues[-1]["detail"]
    inputs = records(raw)
    inputs[1].id = "pmc-forged"
    rows, issues = assemble(raw, inputs)
    assert not rows and "figure identity" in issues[-1]["detail"]


def test_portable_image_paths_do_not_invalidate_linkage():
    case = valid()
    for image in case.images:
        image.path = f"images/{image.sha256}.png"
    verify_case_linkage(case)
    verify_case_linkage(case, xml())


@pytest.mark.parametrize("mutation", ["deleted", "version", "image_order", "evidence", "image_urls", "patient", "id"])
def test_export_boundary_detects_lost_or_tampered_linkage(mutation):
    case = valid()
    if mutation == "deleted":
        del case.metadata["case_linkage"]
    elif mutation == "version":
        case.metadata["case_linkage"]["version"] = "future-unvalidated"
    elif mutation == "image_order":
        case.images.reverse()
    elif mutation == "evidence":
        case.evidence += " Invented claim."
    elif mutation == "image_urls":
        case.metadata["image_urls"].reverse()
    elif mutation == "patient":
        case.patient_id = "synthetic-patient-id"
    else:
        case.id = "pmc-case-forged"
    with pytest.raises(ValueError):
        verify_case_linkage(case)


def test_recomputed_digest_does_not_hide_changed_original_xml_text():
    case = valid()
    link = case.metadata["case_linkage"]
    link["reference_only_paragraphs"][0]["text"] = "Invented history."
    rehash(case)
    # Internal receipt validity alone does not authenticate original publisher text.
    verify_case_linkage(case)
    with pytest.raises(ValueError, match="original case paragraphs"):
        verify_case_linkage(case, xml())


def test_linkage_xrefs_and_image_bindings_remain_checked_after_rehash():
    case = valid()
    case.metadata["case_linkage"]["image_bindings"][0]["figure_id"] = "F2"
    rehash(case)
    with pytest.raises(ValueError, match="image order or binding"):
        verify_case_linkage(case)
    case = valid()
    case.metadata["case_linkage"]["selected_paragraphs"] = []
    rehash(case)
    with pytest.raises(ValueError, match="paragraph-to-figure"):
        verify_case_linkage(case)


def test_unmodified_legacy_figure_has_no_case_claim():
    verify_case_linkage(records(xml())[0])


def test_raw_xml_change_is_detected():
    with pytest.raises(ValueError, match="XML checksum"):
        verify_case_linkage(valid(), xml() + b"\n")


@pytest.mark.parametrize("introduction", [
    "A 20-year-old Japanese woman presented with pain.",
    "A 20-year-old Japanese adult woman presented with pain.",
    "A 20-year-old person presented with pain.",
    "An eighteen-year-old German man presented with pain.",
])
def test_v2_bounded_demographic_modifiers_allow_clear_single_patient(introduction):
    raw = xml().replace(b"A 21-year-old woman presented with knee pain.", introduction.encode())
    rows, issues = assemble(raw)
    assert len(rows) == 1 and not issues
    verify_case_linkage(rows[0], raw)
    assert rows[0].metadata["case_linkage"]["version"] == CASE_LINKAGE_VERSION


@pytest.mark.parametrize("introduction", [
    "A 20-year-old healthy tall athletic Japanese woman presented with pain.",
    "A 20-year-old and another woman presented with pain.",
    "A 20-year-old or a woman presented with pain.",
])
def test_demographic_matching_is_bounded_and_does_not_swallow_connectors(introduction):
    raw = xml().replace(b"A 21-year-old woman presented with knee pain.", introduction.encode())
    rows, issues = assemble(raw)
    assert not rows and issues[-1]["reason"] == "missing_single_patient_narrative"


def test_demographic_modifiers_do_not_hide_multiple_patient_introductions():
    raw = xml(extra="<p>A 40-year-old German man presented with pain.</p>").replace(
        b"A 21-year-old woman", b"A 21-year-old Japanese woman")
    rows, issues = assemble(raw)
    assert not rows and issues[-1]["reason"] == "ambiguous_multiple_cases"


def mixed_reference_xml():
    raw = xml(figures=3, paragraph=(
        'Radiographs show a lesion (<xref ref-type="fig" rid="F1">1</xref>). '
        'CT is illustrated (<xref ref-type="fig" rid="F2">2</xref>). '
        'Biopsy established a reference diagnosis (<xref ref-type="fig" rid="F3">3A</xref>, '
        '<xref ref-type="fig" rid="F3">3B</xref>).'))
    return raw.replace(b"STIR and T1WI images show surrounding edema.", b"Histology of the biopsy specimen.")


@pytest.mark.parametrize("histology_collected", [False, True])
def test_v2_mixed_imaging_histology_references_preserve_linkage_without_label_leakage(histology_collected):
    raw = mixed_reference_xml()
    inputs = records(raw)
    rows, issues = assemble(raw, inputs if histology_collected else inputs[:2])
    assert len(rows) == 1
    if histology_collected:
        assert [issue["reason"] for issue in issues] == ["case_figure_modality_ambiguous"]
    else:
        assert not issues
    case = rows[0]
    linkage = case.metadata["case_linkage"]
    assert case.evidence == "\n\n".join(record.evidence for record in inputs[:2])
    assert "Biopsy established" not in case.evidence and "reference diagnosis" not in case.evidence
    assert "Biopsy established" in linkage["selected_paragraphs"][0]["text"]
    assert linkage["selected_paragraphs"][0]["xrefs"] == ["F1", "F2", "F3"]
    assert linkage["generation_evidence_policy"] == "selected_figure_captions_only"
    assert len(case.images) == 2 and [image.sha256 for image in case.images] == [sha("F1"), sha("F2")]
    omitted = linkage["omitted_figures"]
    assert len(omitted) == 1 and omitted[0]["figure_id"] == "F3"
    assert omitted[0]["caption"] == "Histology of the biopsy specimen."
    assert omitted[0]["reason"] == ("unsupported_or_ambiguous_figure_modality" if histology_collected
                                    else "not_available_from_validated_source_connector")
    refs = linkage["figure_reference_bindings"]
    assert [row["figure_id"] for row in refs] == ["F1", "F2", "F3", "F3"]
    assert [row["selected"] for row in refs] == [True, True, False, False]
    assert refs[2]["xref_text"] == "3A" and refs[3]["xref_text"] == "3B"
    assert refs[2]["xref_locator"] != refs[3]["xref_locator"]
    verify_case_linkage(case)
    verify_case_linkage(case, raw)


def test_v2_dangling_original_figure_reference_is_still_rejected():
    raw = xml(paragraph='See <xref ref-type="fig" rid="F1 F2 missing">images</xref>.')
    rows, issues = assemble(raw)
    assert not rows and issues[-1]["reason"] == "invalid_case_figure_reference"


@pytest.mark.parametrize("change", ["omission", "selected", "xref_target", "xref_locator", "policy", "body_evidence"])
def test_v2_reference_receipts_and_caption_only_policy_survive_self_rehash_checks(change):
    raw = mixed_reference_xml()
    case = assemble(raw, records(raw)[:2])[0][0]
    link = case.metadata["case_linkage"]
    if change == "omission":
        link["omitted_figures"] = []
    elif change == "selected":
        link["figure_reference_bindings"][-1]["selected"] = True
    elif change == "xref_target":
        link["figure_reference_bindings"][-1]["figure_id"] = "F2"
    elif change == "xref_locator":
        link["figure_reference_bindings"][-1]["xref_locator"] = "/article[1]/front[1]/xref[1]"
    elif change == "policy":
        link["generation_evidence_policy"] = "include_final_diagnosis"
    else:
        case.evidence += "\n\n" + link["selected_paragraphs"][0]["text"]
        link["evidence_sha256"] = sha(case.evidence)
    rehash(case)
    with pytest.raises(ValueError):
        verify_case_linkage(case)


def legacy_record(case):
    legacy = case.model_copy(deep=True)
    linkage = legacy.metadata["case_linkage"]
    for field in ("generation_evidence_policy", "figure_reference_bindings", "omitted_figures"):
        del linkage[field]
    linkage["version"] = "pmc-single-case-1"
    legacy.evidence = "\n\n".join([*(row["caption"] for row in linkage["figures"]),
                                    *(row["text"] for row in linkage["selected_paragraphs"])])
    linkage["evidence_sha256"] = sha(legacy.evidence)
    rehash(legacy)
    return legacy


def test_frozen_v1_receipt_keeps_its_original_evidence_and_verification_rules():
    original = legacy_record(valid())
    before = original.model_dump(mode="json")
    verify_case_linkage(original)
    verify_case_linkage(original, xml())
    assert original.model_dump(mode="json") == before
    assert "The lesion is shown" in original.evidence
    assert "The lesion is shown" not in valid().evidence


def test_v1_does_not_inherit_new_patient_or_partial_reference_rules():
    raw = xml().replace(b"A 21-year-old woman", b"A 21-year-old Japanese woman")
    case = legacy_record(assemble(raw)[0][0])
    with pytest.raises(ValueError, match="Single-patient narrative"):
        verify_case_linkage(case, raw)
    raw = mixed_reference_xml()
    case = legacy_record(assemble(raw, records(raw)[:2])[0][0])
    with pytest.raises(ValueError, match="paragraph-to-figure"):
        verify_case_linkage(case)


def test_v2_preserves_each_target_of_a_multi_id_xref():
    raw = xml(paragraph='See <xref ref-type="fig" rid="F1 F2">both figures</xref>.')
    case = assemble(raw)[0][0]
    refs = case.metadata["case_linkage"]["figure_reference_bindings"]
    assert len(refs) == 2 and refs[0]["xref_locator"] == refs[1]["xref_locator"]
    verify_case_linkage(case, raw)
    refs.pop()
    rehash(case)
    with pytest.raises(ValueError, match="xref coverage|xref targets"):
        verify_case_linkage(case)


@pytest.mark.parametrize("caption", [
    "Clinical aspect (A) of the mouth. Periapical radiographs (B-C) show a lesion.",
    "Clinical photograph (A) and CT image (B) show the swelling.",
    "Intraoperative image (A), specimen (B), and radiograph of the excised lesion (C).",
    "Radiographs of the resected tumor.",
    "Gross appearance of the specimen and MRI images.",
    "Macroscopic view (A) and an X-ray (B).",
    "CT image of an ex vivo specimen.",
    "Panoramic radiograph (A) after surgery and bone scintigraphy (B) at follow-up.",
    "X-ray and bone scan showing a lesion.",
    "Positron emission tomography-computed tomography showing increased uptake.",
    "Single photon emission computed tomography of the bone.",
    "CT image and nuclear medicine scan.",
    "MRI (A) and CT (B) show a lesion.",
    "MRI signal voids, as demonstrated in CT (B).",
    "MRI signal voids, as demonstrated in CT images.",
    "MRI signal voids, as demonstrated in CT and MRI panels.",
    "MRI signal voids, as demonstrated in PET/CT.",
])
def test_v3_whole_figure_rejects_unsupported_panels_and_imaging(caption):
    assert figure_modality(caption) is None
    raw = xml().replace(b"CT shows cortical erosion.", caption.encode())
    rows, issues = assemble(raw)
    assert not rows and issues[0]["reason"] == "case_figure_modality_ambiguous"


@pytest.mark.parametrize(("caption", "expected"), [
    ("MRI images show signal voids. These correspond to calcifications as demonstrated in CT.", "MRI"),
    ("MR images demonstrate a thin capsule, as previously seen on computed tomography.", "MRI"),
    ("CT shows a lesion corresponding to the focus as seen on bone scan.", "CT"),
    ("T1W and STIR images show a lesion.", "MRI"),
    ("Intraoperative radiograph shows fixation alignment.", "XR"),
    ("Postoperative CT shows the reconstructed region.", "CT"),
    ("As shown on CT.", None),
    ("", None),
    (None, None),
])
def test_v3_distinguishes_explicit_reference_from_an_attached_modality(caption, expected):
    assert figure_modality(caption) == expected


def test_v3_preserves_comparison_caption_verbatim_and_validates_against_xml():
    caption = "MRI images show signal voids corresponding to calcification as demonstrated in CT."
    raw = xml().replace(b"CT shows cortical erosion.", caption.encode())
    rows, issues = assemble(raw)
    assert len(rows) == 1 and not issues
    case = rows[0]
    assert case.metadata["case_linkage"]["version"] == "pmc-single-case-3"
    assert case.metadata["case_linkage"]["modalities"] == ["MRI", "XR"]
    assert case.metadata["case_linkage"]["figures"][1]["caption"] == caption
    assert caption in case.evidence
    verify_case_linkage(case, raw)


def test_v3_retains_unsupported_figure_and_its_original_xrefs_as_omitted():
    raw = xml(figures=3).replace(b"STIR and T1WI images show surrounding edema.",
                                b"Clinical photograph (A) and radiograph (B).")
    rows, issues = assemble(raw)
    assert len(rows) == 1 and issues[0]["reason"] == "case_figure_modality_ambiguous"
    case = rows[0]
    assert len(case.images) == 2
    link = case.metadata["case_linkage"]
    assert link["omitted_figures"][0]["caption"] == "Clinical photograph (A) and radiograph (B)."
    assert link["omitted_figures"][0]["reason"] == "unsupported_or_ambiguous_figure_modality"
    assert link["figure_reference_bindings"][-1]["selected"] is False
    verify_case_linkage(case, raw)


def historical_v2(raw, monkeypatch):
    """Build a synthetic historical receipt with the frozen V2 interpretation."""
    from finetune_data_lab import case_evidence
    with monkeypatch.context() as patch:
        patch.setattr(case_evidence, "CASE_LINKAGE_VERSION", "pmc-single-case-2")
        patch.setattr(case_evidence, "figure_modality", case_evidence._modality)
        rows, issues = assemble(raw)
    assert len(rows) == 1
    return rows[0]


@pytest.mark.parametrize("version", ["pmc-single-case-1", "pmc-single-case-2"])
@pytest.mark.parametrize("caption", [
    "Clinical aspect (A) and radiograph (B).",
    "Positron emission tomography-computed tomography shows uptake.",
    "Intraoperative image (A), specimen (B), and radiograph of the excised lesion (C).",
])
def test_frozen_v1_v2_receipts_do_not_inherit_v3_modality_changes(version, caption, monkeypatch):
    raw = xml().replace(b"CT shows cortical erosion.", caption.encode())
    # Keep two legacy modalities despite the second figure's old XR classification.
    raw = raw.replace(b"X-ray of the knee shows a lucent lesion.", b"MRI shows a lucent lesion.")
    case = historical_v2(raw, monkeypatch)
    if version == "pmc-single-case-1":
        case = legacy_record(case)
    before = case.model_dump(mode="json")
    verify_case_linkage(case)
    verify_case_linkage(case, raw)
    assert case.model_dump(mode="json") == before
    assert not assemble(raw)[0]


def test_frozen_v2_omission_reason_keeps_its_comparison_interpretation(monkeypatch):
    raw = xml(figures=3).replace(b"STIR and T1WI images show surrounding edema.",
                                b"MRI shows a focus as demonstrated in CT.")
    old = historical_v2(raw, monkeypatch)
    assert old.metadata["case_linkage"]["omitted_figures"][0]["figure_id"] == "F3"
    verify_case_linkage(old, raw)
    new, issues = assemble(raw)
    assert len(new[0].images) == 3 and not issues
    verify_case_linkage(new[0], raw)
