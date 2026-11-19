"""Fictional source-language constructions; never patient material or truth."""
import copy
import importlib

import pytest

from finetune_data_lab import case_cohort as core
from finetune_data_lab.entity_cohort import _pure_statement, _value_allowed
from test_case_cohort import DIAGNOSIS, extraction, fixture, quoted
from test_entity_cohort_adversarial import entity_value, receipt, not_admitted


V5 = core.ENTITY_CASE_COHORT_VERSION


def test_old_rule_schema_prompt_identities_are_unchanged():
    rules = ["75a7b16de62930e1b37f564ab36162956ca081b18b3f03e02e530a4c719b4647",
        "3944421f1251b3514fd3b5778d24089e1edcb705ad80a6ff36d7f38a0ceab517",
        "2cd03fd01f4cbe1b964afbccbc47365118da8a93b371514058ba0a28b1421703",
        "abb07236b8b4d120eb8f1cc86655b54d2aed774ae531eea7eb076c6434100a95"]
    schemas = ["151ad02af4856ba37a3025197a25e62d69e3287077c1502481f3d332a8dd11b1"] * 2 + ["202dcc80d38e0bc2bc0ddf503af0feb20f53ec66522cd22964708bf95d564cec"] * 2
    prompts = ["6a9835a4454a0700056d29dc31578d1e23a366ddc1267139b833940b456f1fa9"] * 2 + ["5ba6d0a692ea78dc4839d7a0163c60fc5e8bec3b782d4919fdc0e159d1e4d0b0", "af4dbe9e1db519da5d97569319d4cd7b877e08fc2154b88fbc02ee924c8b9997"]
    for index in range(4):
        version = f"source-bone-centered-cohort-{index+1}"
        assert core.COHORT_RULES_SHA256_BY_VERSION[version] == rules[index]
        assert core.COHORT_SCHEMA_SHA256_BY_VERSION[version] == schemas[index]
        assert core.COHORT_PROMPT_SHA256_BY_VERSION[version] == prompts[index]
    assert core.CASE_COHORT_VERSION == "source-bone-centered-cohort-3"


def test_new_schema_requires_explicit_groups_and_links_and_direct_import_works():
    record, raw = fixture()
    with pytest.raises(ValueError):
        core.build_cohort_receipt(record, raw, extraction=extraction(record, raw), version=V5)
    module = importlib.import_module("finetune_data_lab.entity_cohort")
    assert module.CohortExtractionV5 is core.cohort_schema(V5)
    assert module.PROMPT is core.cohort_prompt(V5)


@pytest.mark.parametrize("text", [
    "The Exampleoma was confirmed, and WHO grade II remained indeterminate after ancillary histopathological reassessment.",
    "The WHO grade II classification of Exampleoma remained unassignable because insufficient material was available for grading.",
    "The Exampleoma was definitely present, but its WHO grade II classification was considered insufficiently characterized.",
])
def test_anchored_property_constructions_do_not_need_a_clinical_word_dictionary(text):
    record, raw, value = entity_value(attribute_text=text)
    before = copy.deepcopy(value)
    result = receipt(record, raw, value)
    assert core.cohort_decision(result) == "eligible"
    assert result["semantic_extraction"]["assertions"] == before["assertions"]
    assert result["decision"]["gate_projection"]["all_retained_assertion_ids"] == ["a1", "attribute"]
    assert result["decision"]["gate_projection"]["ancillary_attribute_assertion_ids"] == ["attribute"]
    assert len(result["source_assertions"]["assertions"]) == 2
    assert value == before
    core.verify_cohort_receipt(record, raw, result)


def test_mixed_negative_subtype_grade_conclusion_remains_outside_bounded_coverage():
    # This construction mirrors a general pathology writing pattern, while the
    # disease and complete fixture are explicitly invented.
    text = "However, the findings were considered insufficient for a diagnosis of atypical Exampleoma, WHO grade II."
    record, raw, value = entity_value(attribute_text=text, grade_status="negated")
    not_admitted(record, raw, value)
    assert _pure_statement(text, "Exampleoma", "WHO grade II", "grade", "negated") is False


def test_mixed_primary_site_alternative_is_not_assumed_to_be_only_origin():
    text = "The features represented an en plaque Exampleoma with extensive bone invasion, or possibly a primary intradiploic Exampleoma."
    record, raw, value = entity_value(attribute_text=text, attribute_kind="primary_origin",
        attribute_mention="primary intradiploic", value_raw="primary intradiploic")
    not_admitted(record, raw, value)
    assert _value_allowed("primary_origin", "primary intradiploic") is False


def test_two_different_asserted_neoplasms_are_not_merged_as_consistent_entities():
    other = "Biopsy of the same target also reported Exampleosarcoma, a neoplasm."
    record, raw, value = entity_value(extra=f"<p>{other}</p>")
    public = core.cohort_extraction_input(record, raw, version=V5)
    evidence = quoted(public, other)
    a = copy.deepcopy(value["assertions"][0])
    a.update(id="different", diagnosis_mention_raw="Exampleosarcoma", evidence=[evidence],
        lesion_scope_evidence=[evidence], specimen_scope_evidence=[evidence], certainty_wording_evidence=[evidence])
    value["assertions"].append(a)
    value["lesions"][0]["assertion_ids"].append("different")
    value["entity_groups"].append({"entity_id":"different_entity", "entity_mention_raw":"Exampleosarcoma", "entity_assertion_ids":["different"]})
    result = receipt(record, raw, value)
    assert core.cohort_decision(result) == "uncertain"
    assert "competing_disease_entities" in result["decision"]["reason_codes"]


def test_source_method_not_confidence_word_determines_imaging_vs_final_role():
    imaging = "The image shows a calcified nidus, confirming the imaging diagnosis of Exampleoma."
    record, raw = fixture(extra=f"<p>{imaging}</p>")
    value = extraction(record, raw)
    public = core.cohort_extraction_input(record, raw, version=V5)
    quote = quoted(public, imaging)
    a = copy.deepcopy(value["assertions"][0])
    a.update(id="imaging", role="imaging_suspicion", basis="imaging_only", specimen_relation="not_applicable",
        evidence=[quote], lesion_scope_evidence=[quote], specimen_scope_evidence=[], certainty_wording_evidence=[quote])
    value["assertions"].append(a)
    value["lesions"][0]["assertion_ids"].append("imaging")
    value["entity_groups"] = [{"entity_id":"entity", "entity_mention_raw":"Exampleoma", "entity_assertion_ids":["a1", "imaging"]}]
    value["entity_attribute_links"] = []
    result = core.build_cohort_receipt(record, raw, extraction=value, version=V5)
    assert core.cohort_decision(result) == "eligible"
    assert result["semantic_extraction"]["assertions"][1]["assertion_status"] == "asserted"
    wrong = copy.deepcopy(value)
    wrong["assertions"][1]["role"] = "author_final_diagnosis"
    # No silent relabeling of an incorrect saved response: a fresh extraction
    # must make its method distinction explicitly and remain fully auditable.
    assert core.cohort_decision(core.build_cohort_receipt(record,raw,extraction=wrong,version=V5)) == "uncertain"
    assert "SOURCE METHOD GOVERNS ROLE AND BASIS" in core.cohort_prompt(V5)


def test_property_note_and_projection_cannot_be_forged_after_rehash():
    record, raw, value = entity_value()
    result = receipt(record, raw, value)
    result["decision"]["attribute_decisions"][0]["reason_codes"] = ["pretend independent medical validation"]
    result["receipt_sha256"] = core._digest({k:v for k,v in result.items() if k!="receipt_sha256"})
    with pytest.raises(ValueError, match="recomputation"):
        core.verify_cohort_receipt(record, raw, result)
