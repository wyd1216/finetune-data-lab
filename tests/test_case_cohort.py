"""Synthetic source/semantic relationships, not clinical reference labels."""
import copy
import hashlib
import json

import pytest
from pydantic import ValidationError

from finetune_data_lab.case_cohort import (
    CASE_COHORT_VERSION, LEGACY_CASE_COHORT_VERSION, PREVIOUS_CASE_COHORT_VERSION, SUPPORTED_COHORT_VERSIONS,
    COHORT_RULES_SHA256_BY_VERSION, COHORT_EXTRACTOR_PROMPT, COHORT_POLICY_NAME,
    CohortExtraction, CohortExtractionV3, build_cohort_receipt, cohort_decision,
    cohort_extraction_input, cohort_image_indices, verify_cohort_receipt, cohort_schema, cohort_prompt,
)
from test_case_evidence import assemble, xml


DIAGNOSIS = "Biopsy of the knee lesion reported Exampleoma, a benign neoplasm."
LOCATION = "The target lesion is centered in the tibial bone."
PROVENANCE = {"backend": "fixture", "model": "synthetic interpretation",
              "model_resolution": "fixture", "adapter_version": "fixture-1"}


def fixture(*, diagnosis=DIAGNOSIS, location=LOCATION, extra="", namespace=False, figures=2):
    raw = xml(namespace=namespace, figures=figures, extra=f"<p>{location}</p>{extra}")
    raw = raw.replace(b"Biopsy reported a source diagnosis. This is reference evidence only.", diagnosis.encode())
    rows, issues = assemble(raw)
    assert not issues
    return rows[0], raw


def quoted(public, fragment):
    unit = next(u for u in public["text_units"] if fragment in u["text"])
    return {"locator": unit["locator"], "quote": fragment}


def extraction(record, raw, *, diagnosis=DIAGNOSIS, location=LOCATION, name="Exampleoma"):
    public = cohort_extraction_input(record, raw)
    diagnostic, relation = quoted(public, diagnosis), quoted(public, location)
    image = next(u for u in public["text_units"] if "The lesion is shown in Figures" in u["text"])
    return {
        "assertions": [{"id": "a1", "role": "pathology_result", "diagnosis_mention_raw": name,
                        "assertion_status": "asserted", "neoplastic_status": "neoplastic", "basis": "biopsy",
                        "target_scope": "current_target", "specimen_relation": "target_lesion",
                        "terminology_required": False, "evidence": [diagnostic], "lesion_scope_evidence": [diagnostic],
                        "specimen_scope_evidence": [diagnostic], "certainty_wording_evidence": [diagnostic],
                        "semantic_explanation": "Synthetic source interpretation; not image supervision."}],
        "lesions": [{"id": "l1", "assertion_ids": ["a1"], "image_indices": list(range(len(record.images))),
                     "image_scope": "source_asserted_same_target", "image_evidence": [{"locator": image["locator"], "quote": image["text"]}],
                     "anatomy_scope": "appendicular", "bone_relation": "bone_centered_source_description",
                     "relation_evidence": [relation], "certainty_wording_evidence": [relation],
                     "assertion_consistency": "consistent", "unresolved_issues": [],
                     "semantic_explanation": "Synthetic binding to the source target only."}],
        "terminology_links": [], "supersessions": [], "unresolved_issues": [],
    }


def prepared(**kwargs):
    record, raw = fixture(**kwargs)
    return record, raw, extraction(record, raw, **{k: v for k, v in kwargs.items() if k in {"diagnosis", "location"}})


def build(record, raw, value):
    return build_cohort_receipt(record, raw, extraction=value, model_provenance=PROVENANCE)


def rehash(value):
    value["receipt_sha256"] = hashlib.sha256(json.dumps(
        {k: v for k, v in value.items() if k != "receipt_sha256"}, ensure_ascii=False,
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@pytest.mark.parametrize("namespace", [False, True])
def test_exact_source_receipt_is_recomputable_and_does_not_change_original(namespace):
    record, raw, value = prepared(namespace=namespace)
    before = record.model_dump(mode="json")
    receipt = build(record, raw, CohortExtraction.model_validate(value))
    assert receipt["version"] == CASE_COHORT_VERSION
    assert cohort_decision(receipt) == "eligible"
    assert cohort_image_indices(record, raw, receipt) == [0, 1]
    assert receipt["decision"]["bound_figure_ids"] == ["F1", "F2"]
    assert receipt["model_provenance"] == PROVENANCE
    assert record.model_dump(mode="json") == before
    span = receipt["source_assertions"]["assertions"][0]["evidence"][0]
    assert span["quote"] == DIAGNOSIS and span["start"] == 0 and span["end"] == len(DIAGNOSIS)
    assert span["source_xml_sha256"] == hashlib.sha256(raw).hexdigest()
    assert receipt["semantic_extraction"]["assertions"][0]["neoplastic_status"] == "neoplastic"
    assert "neoplastic_status" not in receipt["source_assertions"]["assertions"][0]
    for flag in ("clinical_truth_validated", "semantic_truth_validated", "extraction_completeness_validated", "usable_for_image_answer_support"):
        assert receipt[flag] is False
    assert receipt["same_encounter"] == "not_established"


def test_public_input_stable_across_split_and_image_path_without_qa_or_credentials():
    record, raw, _ = prepared()
    expected = cohort_extraction_input(record, raw)
    record.split = "train"
    record.images[0].path = "/private/relocated.png"
    record.metadata.update({"qa": {"answer": "SECRET_CANDIDATE"}, "api_key": "SECRET_KEY"})
    assert cohort_extraction_input(record, raw) == expected
    text = json.dumps(expected)
    assert "/private" not in text and "SECRET" not in text
    assert "split" not in expected
    expected["image_bindings"][0]["sha256"] = "0" * 64
    assert record.metadata["case_linkage"]["image_bindings"][0]["sha256"] != "0" * 64


def test_missing_extraction_and_empty_semantics_are_uncertain_not_negative():
    record, raw, _ = prepared()
    receipt = build_cohort_receipt(record, raw)
    assert cohort_decision(receipt) == "uncertain"
    assert cohort_image_indices(record, raw, receipt) == []
    assert receipt["extraction_method"] == "not_supplied"
    empty = {"assertions": [], "lesions": [], "terminology_links": [], "supersessions": [], "unresolved_issues": []}
    assert cohort_decision(build(record, raw, empty)) == "uncertain"


@pytest.mark.parametrize("field,new_value", [
    ("role", "imaging_suspicion"), ("role", "differential"), ("role", "prior_history"),
    ("target_scope", "other_lesion"), ("target_scope", "unknown"), ("target_scope", "prior_history"),
    ("assertion_status", "qualified"), ("assertion_status", "negated"),
    ("neoplastic_status", "unknown"), ("basis", "imaging_only"), ("basis", "unspecified"),
    ("specimen_relation", "unknown"), ("specimen_relation", "other_lesion"),
    ("evidence", []), ("lesion_scope_evidence", []), ("specimen_scope_evidence", []),
    ("certainty_wording_evidence", []), ("terminology_required", True),
])
def test_insufficient_assertion_never_admits_images(field, new_value):
    record, raw, value = prepared()
    value["assertions"][0][field] = new_value
    if field == "evidence":
        value["assertions"][0]["certainty_wording_evidence"] = []
    receipt = build(record, raw, value)
    assert cohort_decision(receipt) == "uncertain"
    assert receipt["decision"]["eligible_image_indices"] == []


@pytest.mark.parametrize("field,new_value", [
    ("image_scope", "unknown"), ("image_scope", "other_lesion"), ("image_evidence", []),
    ("image_indices", []), ("bone_relation", "unknown"), ("bone_relation", "qualified_bone_origin"),
    ("anatomy_scope", "unknown"), ("anatomy_scope", "other"), ("relation_evidence", []),
    ("certainty_wording_evidence", []), ("assertion_consistency", "conflicted"),
    ("assertion_consistency", "unknown"), ("unresolved_issues", ["Specimen relationship unresolved"]),
])
def test_insufficient_lesion_relation_never_admits_images(field, new_value):
    record, raw, value = prepared()
    value["lesions"][0][field] = new_value
    assert cohort_decision(build(record, raw, value)) == "uncertain"


@pytest.mark.parametrize("anatomy", ["appendicular", "axial", "craniofacial_jaw"])
def test_anatomy_scope_does_not_require_a_disease_or_article_whitelist(anatomy):
    record, raw, value = prepared()
    value["lesions"][0]["anatomy_scope"] = anatomy
    assert cohort_decision(build(record, raw, value)) == "eligible"


@pytest.mark.parametrize("relation", ["explicitly_soft_tissue_origin_with_bone_involvement", "explicitly_secondary_bone_metastasis"])
def test_definite_outside_cohort_relation_excluded_without_visual_negative(relation):
    record, raw, value = prepared(location="The source describes an explicitly outside-cohort lesion relation.")
    value["lesions"][0]["bone_relation"] = relation
    receipt = build(record, raw, value)
    assert cohort_decision(receipt) == "excluded"
    assert not receipt["usable_for_image_answer_support"]
    assert not receipt["decision"]["eligible_image_indices"]


def test_source_non_neoplastic_final_excluded_but_benign_neoplasm_is_admitted():
    record, raw, value = prepared()
    assert cohort_decision(build(record, raw, value)) == "eligible"
    value["assertions"][0]["neoplastic_status"] = "non_neoplastic"
    assert cohort_decision(build(record, raw, value)) == "excluded"


def test_current_case_not_enough_to_admit_unbound_other_figure():
    record, raw, value = prepared(figures=3)
    value["lesions"][0]["image_indices"] = [0, 1]
    receipt = build(record, raw, value)
    assert cohort_image_indices(record, raw, receipt) == [0, 1]
    assert receipt["decision"]["bound_figure_ids"] == ["F1", "F2"]


def test_citation_token_without_surrounding_relation_not_sufficient():
    record, raw, value = prepared()
    value["lesions"][0]["image_evidence"][0]["quote"] = "1"
    receipt = build(record, raw, value)
    assert cohort_decision(receipt) == "uncertain"
    assert "missing_exact_target_image_link" in receipt["decision"]["reason_codes"]


def test_same_paragraph_but_wrong_sentence_not_image_link():
    record, raw, value = prepared()
    value["lesions"][0]["image_evidence"] = value["assertions"][0]["evidence"]
    assert cohort_decision(build(record, raw, value)) == "uncertain"


def test_conflicting_descriptions_for_same_image_cannot_average_out():
    record, raw, value = prepared()
    other = copy.deepcopy(value["lesions"][0])
    other.update(id="l2", image_scope="unknown", image_indices=[0])
    value["lesions"].append(other)
    receipt = build(record, raw, value)
    assert cohort_decision(receipt) == "uncertain"
    assert receipt["decision"]["eligible_image_indices"] == []


def test_unassigned_current_final_assertion_cannot_be_ignored():
    record, raw, value = prepared(extra="<p>Resection of the same knee lesion reported a non-neoplastic process.</p>")
    conflicting = copy.deepcopy(value["assertions"][0])
    sentence = quoted(cohort_extraction_input(record, raw), "Resection of the same knee lesion reported a non-neoplastic process.")
    conflicting.update(id="a2", diagnosis_mention_raw="non-neoplastic process", basis="resection_pathology",
                       neoplastic_status="non_neoplastic", evidence=[sentence], lesion_scope_evidence=[sentence],
                       specimen_scope_evidence=[sentence], certainty_wording_evidence=[sentence])
    value["assertions"].append(conflicting)
    receipt = build(record, raw, value)
    assert cohort_decision(receipt) == "uncertain"
    assert "unassigned_target_final_assertion" in receipt["decision"]["reason_codes"]
    value["lesions"][0]["assertion_ids"].append("a2")
    assert "conflicting_target_final_assertions" in build(record, raw, value)["decision"]["reason_codes"]


def test_ambiguous_image_conflicts_propagate_through_connected_lesions():
    record, raw, value = prepared(figures=3)
    first = value["lesions"][0]
    first["image_indices"] = [0, 1]
    second = copy.deepcopy(first)
    second.update(id="l2", image_indices=[1, 2])
    third = copy.deepcopy(first)
    third.update(id="l3", image_indices=[2], image_scope="unknown")
    value["lesions"] = [first, second, third]
    receipt = build(record, raw, value)
    assert cohort_decision(receipt) == "uncertain"
    assert all(not row["eligible_image_indices"] for row in receipt["decision"]["lesion_decisions"])


def test_trimmed_sentence_quote_preserves_meaningful_body_scope():
    record, raw = fixture()
    raw = raw.replace(b"The lesion is shown in Figures", b"More imaging was acquired. The lesion is shown in Figures")
    record = assemble(raw)[0][0]
    value = extraction(record, raw)
    value["lesions"][0]["image_evidence"][0]["quote"] = "The lesion is shown in Figures 1 and 2 ."
    # Existing JATS whitespace canonicalization places a space before punctuation.
    unit = next(u for u in cohort_extraction_input(record, raw)["text_units"] if "More imaging" in u["text"])
    value["lesions"][0]["image_evidence"][0]["quote"] = unit["text"].split("More imaging was acquired. ", 1)[1]
    assert cohort_decision(build(record, raw, value)) == "eligible"


def test_text_size_limit_is_explicit_not_truncated():
    record, raw = fixture(extra="<p>" + "x" * 32001 + "</p>")
    with pytest.raises(ValueError, match="text_limit"):
        cohort_extraction_input(record, raw)


def test_original_xml_entity_content_is_rejected():
    record, raw, _ = prepared()
    malformed = b'<!DOCTYPE article [<!ENTITY x "value">]>' + raw
    with pytest.raises(ValueError):
        cohort_extraction_input(record, malformed)


def test_background_can_define_abbreviation_but_cannot_diagnose_patient():
    record, raw = fixture(diagnosis="Biopsy of the knee lesion reported EXM.")
    raw = raw.replace(b"Background.", b"Exampleoma (EXM) is a synthetic neoplastic term.")
    record = assemble(raw)[0][0]
    value = extraction(record, raw, diagnosis="Biopsy of the knee lesion reported EXM.", name="EXM")
    value["assertions"][0]["terminology_required"] = True
    assert cohort_decision(build(record, raw, value)) == "uncertain"
    definition = quoted(cohort_extraction_input(record, raw), "Exampleoma (EXM) is a synthetic neoplastic term.")
    value["terminology_links"] = [{"assertion_id": "a1", "literal_term": "EXM", "definition_evidence": [definition],
                                   "interpretation": "Source defines this abbreviation; no outside ontology."}]
    assert cohort_decision(build(record, raw, value)) == "eligible"
    value["assertions"][0]["evidence"] = [definition]
    with pytest.raises(ValueError, match="source_scope"):
        build(record, raw, value)


def test_caption_diagnosis_does_not_substitute_for_case_final_assertion():
    record, raw, value = prepared()
    caption = next(u for u in cohort_extraction_input(record, raw)["text_units"] if u["kind"] == "figure_caption")
    value["assertions"][0]["evidence"] = [{"locator": caption["locator"], "quote": caption["text"]}]
    with pytest.raises(ValueError, match="source_scope"):
        build(record, raw, value)


def test_conflicting_final_results_need_explicit_source_resolution():
    extra = "<p>An earlier biopsy of the knee lesion reported Exampleoma as non-neoplastic.</p><p>The final result superseded the earlier biopsy interpretation.</p>"
    record, raw, value = prepared(extra=extra)
    earlier = copy.deepcopy(value["assertions"][0])
    evidence = quoted(cohort_extraction_input(record, raw), "An earlier biopsy of the knee lesion reported Exampleoma as non-neoplastic.")
    earlier.update(id="a0", neoplastic_status="non_neoplastic", evidence=[evidence],
                   lesion_scope_evidence=[evidence], specimen_scope_evidence=[evidence], certainty_wording_evidence=[evidence])
    value["assertions"].insert(0, earlier)
    value["lesions"][0]["assertion_ids"] = ["a0", "a1"]
    assert cohort_decision(build(record, raw, value)) == "uncertain"
    value["supersessions"] = [{"earlier_assertion_id": "a0", "later_assertion_id": "a1", "resolution_evidence": []}]
    assert cohort_decision(build(record, raw, value)) == "uncertain"
    value["supersessions"][0]["resolution_evidence"] = [quoted(cohort_extraction_input(record, raw), "The final result superseded the earlier biopsy interpretation.")]
    assert cohort_decision(build(record, raw, value)) == "eligible"
    value["supersessions"].append({"earlier_assertion_id": "a1", "later_assertion_id": "a0", "resolution_evidence": []})
    with pytest.raises(ValueError, match="cyclic"):
        build(record, raw, value)


def test_imaging_suspicion_cannot_supersede_conflicting_final_pathology():
    record, raw, value = prepared(extra="<p>The article compares the later image impression with earlier pathology.</p>")
    conflicting = copy.deepcopy(value["assertions"][0])
    conflicting.update(id="a0", neoplastic_status="non_neoplastic")
    later_imaging = copy.deepcopy(value["assertions"][0])
    later_imaging.update(id="a2", role="imaging_suspicion", basis="imaging_only")
    value["assertions"] = [conflicting, value["assertions"][0], later_imaging]
    value["lesions"][0]["assertion_ids"] = ["a0", "a1", "a2"]
    value["supersessions"] = [{"earlier_assertion_id": "a0", "later_assertion_id": "a2",
                               "resolution_evidence": [quoted(cohort_extraction_input(record, raw),
                                   "The article compares the later image impression with earlier pathology.")]}]
    receipt = build(record, raw, value)
    assert cohort_decision(receipt) == "uncertain"
    assert "conflicting_target_final_assertions" in receipt["decision"]["reason_codes"]


def test_mapped_but_unknown_final_scope_cannot_be_ignored():
    record, raw, value = prepared()
    ambiguous = copy.deepcopy(value["assertions"][0])
    ambiguous.update(id="a2", target_scope="unknown")
    value["assertions"].append(ambiguous)
    value["lesions"][0]["assertion_ids"].append("a2")
    receipt = build(record, raw, value)
    assert cohort_decision(receipt) == "uncertain"
    assert "unresolved_final_assertion_target_scope" in receipt["decision"]["reason_codes"]


@pytest.mark.parametrize("change", ["quote", "locator", "diagnosis", "certainty", "unknown_image", "unknown_assertion", "duplicate_id"])
def test_malformed_binding_rejected(change):
    record, raw, value = prepared()
    assertion, lesion = value["assertions"][0], value["lesions"][0]
    if change == "quote":
        assertion["evidence"][0] = dict(assertion["evidence"][0], quote="Invented diagnosis.")
    elif change == "locator":
        assertion["evidence"][0] = dict(assertion["evidence"][0], locator="/not/a/source/node")
    elif change == "diagnosis":
        assertion["diagnosis_mention_raw"] = "Unmentioned subtype"
    elif change == "certainty":
        assertion["certainty_wording_evidence"] = lesion["relation_evidence"]
    elif change == "unknown_image":
        lesion["image_indices"] = [0, 7]
    elif change == "unknown_assertion":
        lesion["assertion_ids"] = ["absent"]
    else:
        value["assertions"].append(copy.deepcopy(assertion))
    with pytest.raises(ValueError):
        build(record, raw, value)


def test_ambiguous_quote_rejected_instead_of_selecting_occurrence():
    record, raw, value = prepared(diagnosis="Biopsy of the knee lesion reported Exampleoma. Exampleoma remained the source conclusion.")
    value["assertions"][0]["evidence"][0]["quote"] = "Exampleoma"
    with pytest.raises(ValueError, match="ambiguous"):
        build(record, raw, value)


@pytest.mark.parametrize("change", ["status", "indices", "span", "flags", "provenance", "extra"])
def test_rehashed_receipt_tampering_does_not_override_recomputation(change):
    record, raw, value = prepared()
    receipt = build(record, raw, value)
    if change == "status":
        receipt["decision"]["status"] = "excluded"
    elif change == "indices":
        receipt["decision"]["eligible_image_indices"] = [1]
    elif change == "span":
        receipt["source_assertions"]["assertions"][0]["evidence"][0]["start"] = 1
    elif change == "flags":
        receipt["clinical_truth_validated"] = True
    elif change == "provenance":
        receipt["model_provenance"]["api_key"] = "secret"
    else:
        receipt["unexpected"] = "anything"
    rehash(receipt)
    with pytest.raises(ValueError):
        verify_cohort_receipt(record, raw, receipt)


def test_xml_and_actual_record_binding_required_for_verification():
    record, raw, value = prepared()
    receipt = build(record, raw, value)
    with pytest.raises(ValueError):
        verify_cohort_receipt(record, raw.replace(b"benign", b"malignant"), receipt)
    record.images.reverse()
    with pytest.raises(ValueError):
        verify_cohort_receipt(record, raw, receipt)


@pytest.mark.parametrize("change", ["unknown_field", "unknown_enum", "boolean_index", "unsorted", "list_limit", "text_limit"])
def test_structured_schema_is_strict_and_bounded(change):
    record, raw, value = prepared()
    if change == "unknown_field":
        value["clinical_truth"] = True
    elif change == "unknown_enum":
        value["lesions"][0]["bone_relation"] = "trust_me"
    elif change == "boolean_index":
        value["lesions"][0]["image_indices"] = [False, 1]
    elif change == "unsorted":
        value["lesions"][0]["image_indices"] = [1, 0]
    elif change == "list_limit":
        value["assertions"] *= 13
    else:
        value["unresolved_issues"] = ["x" * 801]
    with pytest.raises(ValidationError):
        build(record, raw, value)


def test_no_policy_fallback_and_no_credentials_in_public_provenance():
    record, raw, value = prepared()
    with pytest.raises(ValueError, match="unsupported_cohort_policy"):
        cohort_extraction_input(record, raw, "off")
    with pytest.raises(ValueError, match="provenance"):
        build_cohort_receipt(record, raw, extraction=value, model_provenance={**PROVENANCE, "base_url": "https://private"})
    assert "untrusted data" in COHORT_EXTRACTOR_PROMPT and "not an image judge" in COHORT_EXTRACTOR_PROMPT
    assert COHORT_POLICY_NAME not in {"primary_bone_tumor", "clinical_truth"}


def compound_fixture():
    diagnosis = "Biopsy of the knee lesion reported ALA with BETA, a benign neoplasm."
    _, raw = fixture(diagnosis=diagnosis)
    definitions = ["Alpha lesion (ALA) is a synthetic neoplastic term.",
                   "Beta alteration (BETA) is a synthetic associated feature."]
    raw = raw.replace(b"Background.", " ".join(definitions).encode())
    record = assemble(raw)[0][0]
    value = extraction(record, raw, diagnosis=diagnosis, name="ALA with BETA")
    value["assertions"][0]["terminology_required"] = True
    public = cohort_extraction_input(record, raw)
    value["terminology_links"] = [
        {"assertion_id": "a1", "literal_term": term, "definition_evidence": [quoted(public, definition)],
         "interpretation": "Same-document synthetic definition, not independent clinical truth."}
        for term, definition in zip(("ALA", "BETA"), definitions, strict=True)
    ]
    return record, raw, value


def test_v1_frozen_receipt_and_input_hashes_reproduce_exactly():
    # Recorded before adding V2, from the clearly synthetic fixture above.
    record, raw, value = prepared()
    receipt = build_cohort_receipt(record, raw, extraction=value, model_provenance=PROVENANCE,
                                    version=LEGACY_CASE_COHORT_VERSION)
    assert receipt["receipt_sha256"] == "1a2a1f96666d78e361e49366b3520dfe40c7fe823e25541d9d842a0a5c34b06d"
    assert receipt["input_sha256"] == "ab2105e393f8ab22e21e79d25c7bd281ac38d6bfd19e8b730fd80e229f84f37e"
    assert receipt["policy_sha256"] == "75a7b16de62930e1b37f564ab36162956ca081b18b3f03e02e530a4c719b4647"
    verify_cohort_receipt(record, raw, receipt)
    assert cohort_image_indices(record, raw, receipt) == [0, 1]
    modern = build(record, raw, value)
    assert modern["version"] == "source-bone-centered-cohort-3"
    assert modern["input_sha256"] != receipt["input_sha256"]
    assert modern["receipt_sha256"] != receipt["receipt_sha256"]
    assert SUPPORTED_COHORT_VERSIONS == (LEGACY_CASE_COHORT_VERSION, PREVIOUS_CASE_COHORT_VERSION,
                                        CASE_COHORT_VERSION, "source-bone-centered-cohort-4",
                                        "source-bone-centered-cohort-5")


def test_v2_compound_diagnosis_keeps_both_exact_definitions_without_overwriting():
    record, raw, value = compound_fixture()
    receipt = build(record, raw, value)
    assert cohort_decision(receipt) == "eligible"
    links = receipt["source_assertions"]["terminology_links"]
    assert [(link["assertion_id"], link["literal_term"]) for link in links] == [("a1", "ALA"), ("a1", "BETA")]
    assert all(len(link["definition_evidence"]) == 1 for link in links)
    assert links[0]["definition_evidence"][0]["quote"] != links[1]["definition_evidence"][0]["quote"]
    verify_cohort_receipt(record, raw, receipt)
    with pytest.raises(ValueError, match="cohort_invalid_terminology_assertion"):
        build_cohort_receipt(record, raw, extraction=value, version=LEGACY_CASE_COHORT_VERSION)


def test_v2_compound_structure_fix_does_not_override_other_source_uncertainty():
    record, raw, value = compound_fixture()
    value["lesions"][0]["unresolved_issues"] = ["A source statement remains qualified."]
    receipt = build(record, raw, value)
    assert cohort_decision(receipt) == "uncertain"
    assert not receipt["decision"]["eligible_image_indices"]
    assert len(receipt["source_assertions"]["terminology_links"]) == 2


@pytest.mark.parametrize("terminology_required", [True, False])
@pytest.mark.parametrize("missing_index", [0, 1])
def test_v2_every_declared_term_needs_its_own_definition(terminology_required, missing_index):
    record, raw, value = compound_fixture()
    value["assertions"][0]["terminology_required"] = terminology_required
    value["terminology_links"][missing_index]["definition_evidence"] = []
    receipt = build(record, raw, value)
    assert cohort_decision(receipt) == "uncertain"
    assert "unresolved_target_final_assertion" in receipt["decision"]["reason_codes"]
    assert not cohort_image_indices(record, raw, receipt)


@pytest.mark.parametrize("changed_quote", [False, True])
def test_v2_duplicate_assertion_term_pair_rejected_even_with_different_quote(changed_quote):
    record, raw, value = compound_fixture()
    duplicate = copy.deepcopy(value["terminology_links"][0])
    if changed_quote:
        unit = next(u for u in cohort_extraction_input(record, raw)["text_units"] if u["kind"] == "terminology_only")
        duplicate["definition_evidence"] = [{"locator": unit["locator"], "quote": unit["text"]}]
    value["terminology_links"].append(duplicate)
    with pytest.raises(ValueError, match="cohort_invalid_terminology_assertion"):
        build(record, raw, value)


def test_v2_same_literal_term_for_distinct_assertions_is_valid():
    record, raw, value = compound_fixture()
    value["assertions"].append({**copy.deepcopy(value["assertions"][0]), "id": "a2"})
    value["lesions"][0]["assertion_ids"].append("a2")
    value["terminology_links"].append({**copy.deepcopy(value["terminology_links"][0]), "assertion_id": "a2"})
    receipt = build(record, raw, value)
    assert len(receipt["source_assertions"]["terminology_links"]) == 3
    assert cohort_decision(receipt) == "eligible"


@pytest.mark.parametrize("bad_term", ["OTHER", "ala"])
def test_v2_term_must_preserve_diagnosis_literal_value(bad_term):
    record, raw, value = compound_fixture()
    value["terminology_links"][0]["literal_term"] = bad_term
    with pytest.raises(ValueError, match="cohort_terminology_not_in_diagnosis"):
        build(record, raw, value)


def test_v2_each_term_quote_is_independently_verified():
    record, raw, value = compound_fixture()
    value["terminology_links"][1]["definition_evidence"] = copy.deepcopy(value["terminology_links"][0]["definition_evidence"])
    with pytest.raises(ValueError, match="cohort_terminology_definition_missing_literal_term"):
        build(record, raw, value)


def test_v1_optional_missing_terminology_keeps_original_semantics():
    record, raw, value = compound_fixture()
    value["terminology_links"] = value["terminology_links"][:1]
    value["terminology_links"][0]["definition_evidence"] = []
    value["assertions"][0]["terminology_required"] = False
    legacy = build_cohort_receipt(record, raw, extraction=value, version=LEGACY_CASE_COHORT_VERSION)
    assert cohort_decision(legacy) == "eligible"
    verify_cohort_receipt(record, raw, legacy)
    assert cohort_decision(build(record, raw, value)) == "uncertain"


def test_relabelled_v2_compound_receipt_cannot_evade_frozen_v1_validation():
    record, raw, value = compound_fixture()
    receipt = build_cohort_receipt(record, raw, extraction=value, version=PREVIOUS_CASE_COHORT_VERSION)
    receipt["version"] = LEGACY_CASE_COHORT_VERSION
    receipt["policy_sha256"] = COHORT_RULES_SHA256_BY_VERSION[LEGACY_CASE_COHORT_VERSION]
    rehash(receipt)
    with pytest.raises(ValueError, match="cohort_invalid_terminology_assertion"):
        verify_cohort_receipt(record, raw, receipt)


@pytest.mark.parametrize("version", ["unknown", "source-bone-centered-cohort-6", None, []])
def test_unsupported_versions_fail_closed(version):
    record, raw, value = prepared()
    with pytest.raises(ValueError, match="unsupported_cohort_version"):
        build_cohort_receipt(record, raw, extraction=value, version=version)


@pytest.mark.parametrize("compound", [False, True])
def test_v2_frozen_receipts_inputs_schema_prompt_and_rules_reproduce_exactly(compound):
    # Captured from the previous implementation before V3; source fixture is synthetic.
    record, raw, value = compound_fixture() if compound else prepared()
    receipt = build_cohort_receipt(record, raw, extraction=value, model_provenance=PROVENANCE,
                                   version=PREVIOUS_CASE_COHORT_VERSION)
    assert receipt["receipt_sha256"] == (
        "bfdd703df5d9d990787714cd5ff83c319fa24418b586bdcbca92eeaf76008ffb" if compound else
        "2ac64434d48fdb98309b735b72363c2ffce523cfda4d987e622007befd270514")
    assert receipt["input_sha256"] == (
        "fea10483b783fbb0b0378bad74d39de531ea0089d217f7d09c67559b968d9f9d" if compound else
        "fd3bedcd1668efa1783fa8085e2dadf5de262786acaeb2f4ea511e51b9fa7f10")
    assert receipt["policy_sha256"] == "3944421f1251b3514fd3b5778d24089e1edcb705ad80a6ff36d7f38a0ceab517"
    assert receipt["schema_sha256"] == "151ad02af4856ba37a3025197a25e62d69e3287077c1502481f3d332a8dd11b1"
    assert receipt["prompt_sha256"] == "6a9835a4454a0700056d29dc31578d1e23a366ddc1267139b833940b456f1fa9"
    assert cohort_schema(PREVIOUS_CASE_COHORT_VERSION) is CohortExtraction
    assert cohort_schema() is CohortExtractionV3
    assert hashlib.sha256(cohort_prompt(PREVIOUS_CASE_COHORT_VERSION).encode()).hexdigest() == receipt["prompt_sha256"]
    verify_cohort_receipt(record, raw, receipt)


def partially_bound_fixture(*, panel=True, extra=""):
    _, raw, _ = prepared(figures=3, extra=extra)
    # Separate the third citation from the shared first-two-figure citation;
    # a panel qualifier must never be promoted to whole-figure scope.
    raw = raw.replace(b' and <xref ref-type="fig" rid="F3">3</xref>',
        b'.</p><p>The target lesion is also shown in Figure <xref ref-type="fig" rid="F3">'
        + (b'3A' if panel else b'3') + b'</xref>')
    record = assemble(raw)[0][0]
    value = extraction(record, raw)
    if panel:
        public = cohort_extraction_input(record, raw)
        unit = next(u for u in public["text_units"] if u["text"].startswith("The target lesion is also shown"))
        value["lesions"][0]["image_evidence"].append({"locator": unit["locator"], "quote": unit["text"]})
    return record, raw, value


@pytest.mark.parametrize("panel", [False, True])
def test_v3_missing_whole_figure_link_excludes_only_that_image_when_other_gates_pass(panel):
    record, raw, value = partially_bound_fixture(panel=panel)
    before = copy.deepcopy(value)
    for version in (LEGACY_CASE_COHORT_VERSION, PREVIOUS_CASE_COHORT_VERSION):
        old = build_cohort_receipt(record, raw, extraction=value, version=version)
        assert cohort_decision(old) == "uncertain" and not old["decision"]["eligible_image_indices"]
        verify_cohort_receipt(record, raw, old)
    receipt = build(record, raw, value)
    assert cohort_decision(receipt) == "eligible"
    assert cohort_image_indices(record, raw, receipt) == [0, 1]
    lesion = receipt["decision"]["lesion_decisions"][0]
    assert lesion["candidate_image_indices"] == [0, 1, 2]
    assert lesion["bound_image_indices"] == [0, 1]
    assert lesion["unbound_image_indices"] == [2]
    assert lesion["image_exclusions"] == [{"image_index": 2, "reason": "missing_exact_target_image_link"}]
    assert value == before and receipt["semantic_extraction"]["lesions"][0]["image_indices"] == [0, 1, 2]


def test_v3_removed_figure_caption_cannot_establish_retained_bone_relation():
    record, raw, value = partially_bound_fixture()
    unit = next(u for u in cohort_extraction_input(record, raw)["text_units"]
                if u["kind"] == "figure_caption" and u["figure_id"] == "F3")
    quote = {"locator": unit["locator"], "quote": unit["text"]}
    value["lesions"][0].update(relation_evidence=[quote], certainty_wording_evidence=[quote])
    receipt = build(record, raw, value)
    assert cohort_decision(receipt) == "uncertain"
    assert "bone_relation_caption_not_selected" in receipt["decision"]["reason_codes"]
    assert cohort_image_indices(record, raw, receipt) == []


@pytest.mark.parametrize("failure", ["specimen", "qualified_final", "same_target", "relation", "anatomy",
    "lesion_issue", "global_issue", "conflicting_final", "overlapping_target"])
def test_v3_partial_image_binding_cannot_discard_a_critical_failure(failure):
    record, raw, value = partially_bound_fixture()
    if failure == "specimen":
        value["assertions"][0]["specimen_relation"] = "unknown"
    elif failure == "qualified_final":
        value["assertions"][0]["assertion_status"] = "qualified"
    elif failure == "same_target":
        value["lesions"][0]["image_scope"] = "unknown"
    elif failure == "relation":
        value["lesions"][0]["bone_relation"] = "qualified_bone_origin"
    elif failure == "anatomy":
        value["lesions"][0]["anatomy_scope"] = "unknown"
    elif failure == "lesion_issue":
        value["lesions"][0]["unresolved_issues"] = ["Target subsite remains unreconciled."]
    elif failure == "global_issue":
        value["unresolved_issues"] = ["Primary origin is unknown; this text is not a typed exemption."]
    elif failure == "conflicting_final":
        conflicting = copy.deepcopy(value["assertions"][0])
        conflicting.update(id="a2", neoplastic_status="non_neoplastic")
        value["assertions"].append(conflicting)
        value["lesions"][0]["assertion_ids"].append("a2")
    else:
        conflicting = copy.deepcopy(value["lesions"][0])
        conflicting.update(id="l2", image_scope="unknown", image_indices=[0])
        value["lesions"].append(conflicting)
    receipt = build(record, raw, value)
    assert cohort_decision(receipt) == "uncertain"
    assert cohort_image_indices(record, raw, receipt) == []


def scoped_origin_fixture():
    limitation = "The source does not establish primary bone origin."
    record, raw, value = partially_bound_fixture(extra=f"<p>{limitation}</p>")
    value["lesions"][0]["scope_notes"] = [{"kind": "primary_origin_not_established",
        "evidence": [quoted(cohort_extraction_input(record, raw), limitation)],
        "explanation": "Primary origin is not claimed; the source separately describes the bone-centered target."}]
    return record, raw, value


def test_v3_typed_origin_limit_preserved_without_requiring_primary_origin_proof():
    record, raw, value = scoped_origin_fixture()
    receipt = build(record, raw, value)
    assert cohort_image_indices(record, raw, receipt) == [0, 1]
    assert receipt["semantic_extraction"]["lesions"][0]["bone_relation"] == "bone_centered_source_description"
    note = receipt["source_assertions"]["lesions"][0]["scope_notes"][0]
    assert note["kind"] == "primary_origin_not_established"
    assert note["evidence"][0]["quote"] == "The source does not establish primary bone origin."
    assert note["evidence"][0]["source_kind"] == "case_body"
    assert receipt["clinical_truth_validated"] is receipt["usable_for_image_answer_support"] is False
    for version in (LEGACY_CASE_COHORT_VERSION, PREVIOUS_CASE_COHORT_VERSION):
        with pytest.raises(ValidationError):
            build_cohort_receipt(record, raw, extraction=value, version=version)


@pytest.mark.parametrize("relation", ["qualified_bone_origin", "unknown",
    "explicitly_soft_tissue_origin_with_bone_involvement", "explicitly_secondary_bone_metastasis"])
def test_v3_scope_note_never_overrides_bone_relation_gate(relation):
    record, raw, value = scoped_origin_fixture()
    # Exclude the unbound image explicitly so outside-cohort classification is
    # not obscured by an unrelated image-binding defect in this counterexample.
    value["lesions"][0].update(bone_relation=relation, image_indices=[0, 1])
    receipt = build(record, raw, value)
    assert cohort_decision(receipt) == ("excluded" if relation.startswith("explicitly_") else "uncertain")
    assert not cohort_image_indices(record, raw, receipt)


@pytest.mark.parametrize("failure", ["unresolved_issue", "specimen", "non_neoplastic", "uncertain_final"])
def test_v3_scope_note_does_not_waive_other_cohort_requirements(failure):
    record, raw, value = scoped_origin_fixture()
    value["lesions"][0]["image_indices"] = [0, 1]
    if failure == "unresolved_issue":
        value["lesions"][0]["unresolved_issues"] = ["Origin remains unknown and this remains an explicit unresolved issue."]
    elif failure == "specimen":
        value["assertions"][0]["specimen_relation"] = "unknown"
    elif failure == "non_neoplastic":
        value["assertions"][0]["neoplastic_status"] = "non_neoplastic"
    else:
        value["assertions"][0]["assertion_status"] = "qualified"
    receipt = build(record, raw, value)
    assert cohort_decision(receipt) != "eligible"
    assert not cohort_image_indices(record, raw, receipt)


@pytest.mark.parametrize("change", ["kind", "empty", "fabricated", "background"])
def test_v3_scope_notes_require_exact_case_evidence_and_supported_type(change):
    record, raw, value = scoped_origin_fixture()
    note = value["lesions"][0]["scope_notes"][0]
    if change == "kind":
        note["kind"] = "ignore_unknown_specimen"
    elif change == "empty":
        note["evidence"] = []
    elif change == "fabricated":
        note["evidence"][0]["quote"] = "Invented origin limitation."
    else:
        unit = next(u for u in cohort_extraction_input(record, raw)["text_units"] if u["kind"] == "terminology_only")
        note["evidence"] = [{"locator": unit["locator"], "quote": unit["text"]}]
    with pytest.raises(ValueError):
        build(record, raw, value)


def test_v3_rehashed_removed_image_admission_and_scope_note_span_tampering_rejected():
    record, raw, value = scoped_origin_fixture()
    original = build(record, raw, value)
    for change in ("image", "note"):
        receipt = copy.deepcopy(original)
        if change == "image":
            receipt["decision"]["eligible_image_indices"].append(2)
        else:
            receipt["source_assertions"]["lesions"][0]["scope_notes"][0]["evidence"][0]["start"] += 1
        rehash(receipt)
        with pytest.raises(ValueError, match="recomputation"):
            verify_cohort_receipt(record, raw, receipt)
