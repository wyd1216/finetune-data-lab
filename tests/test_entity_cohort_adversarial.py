"""Independent synthetic attacks on entity/property separation, not medical truth.

The positive control uses an invented tumor name. Every negative changes a
specific source relationship or gate; no network, image download or model runs.
"""
import copy

import pytest

from finetune_data_lab.case_cohort import (
    build_cohort_receipt, cohort_decision, cohort_extraction_input,
    cohort_image_indices, verify_cohort_receipt,
)
from finetune_data_lab.case_evidence import assemble_single_case
from test_case_cohort import extraction, fixture, quoted
from test_case_evidence import XML_URL, records as figure_records


V5 = "source-bone-centered-cohort-5"
GRADE = "The Exampleoma was definitely present, but its WHO grade II classification remained uncertain."
ORIGIN = "The primary bone origin of Exampleoma remained uncertain."
SUBTYPE = "The epithelioid histologic subtype of Exampleoma was favored."
OTHER = "Biopsy of the same target instead reported Exampleitis, a non-neoplastic lesion."


def clinical_record(raw):
    rows, issues = assemble_single_case(raw, figure_records(raw), xml_url=XML_URL,
        version="pmc-single-case-4")
    assert not issues and len(rows) == 1
    return rows[0]


def entity_value(*, extra="", grade_status="qualified", attribute_kind="grade", attribute_text=GRADE,
                 attribute_mention="WHO grade II", value_raw="WHO grade II"):
    record, raw = fixture(extra=f"<p>{attribute_text}</p>{extra}")
    record = clinical_record(raw)
    value = extraction(record, raw)
    value["entity_groups"] = [{"entity_id": "e1", "entity_mention_raw": "Exampleoma", "entity_assertion_ids": ["a1"]}]
    public = cohort_extraction_input(record, raw, version=V5)
    citation = quoted(public, attribute_text)
    attribute = copy.deepcopy(value["assertions"][0])
    attribute.update(id="attribute", diagnosis_mention_raw=attribute_mention,
        assertion_status=grade_status, neoplastic_status="unknown", evidence=[citation],
        lesion_scope_evidence=[citation], specimen_scope_evidence=[citation], certainty_wording_evidence=[citation])
    value["assertions"].append(attribute)
    value["lesions"][0]["assertion_ids"].append("attribute")
    value["entity_attribute_links"] = [{"attribute_assertion_id": "attribute", "entity_id": "e1",
        "entity_assertion_id": "a1", "attribute_kind": attribute_kind, "value_raw": value_raw,
        "relation_evidence": [citation]}]
    return record, raw, value


def receipt(record, raw, value):
    return build_cohort_receipt(record, raw, extraction=value, version=V5)


def not_admitted(record, raw, value):
    # Invalid exact evidence/schema is as fail-closed as an uncertain decision.
    # Positive controls below ensure this cannot pass by breaking all v5 input.
    try:
        result = receipt(record, raw, value)
    except ValueError:
        return
    assert cohort_decision(result) != "eligible"
    assert result["decision"]["eligible_image_indices"] == []


def test_uncertain_grade_is_preserved_beside_a_definite_source_entity():
    record, raw, value = entity_value()
    result = receipt(record, raw, value)
    assert cohort_decision(result) == "eligible"
    assert cohort_image_indices(record, raw, result) == [0, 1]
    assert result["semantic_extraction"]["assertions"][1]["assertion_status"] == "qualified"
    assert len(result["semantic_extraction"]["assertions"]) == 2
    assert result["semantic_truth_validated"] is False and result["usable_for_image_answer_support"] is False
    verify_cohort_receipt(record, raw, result)


@pytest.mark.parametrize("status", ["qualified", "unresolved", "negated"])
def test_an_ancillary_property_cannot_supply_a_missing_definite_entity(status):
    record, raw, value = entity_value()
    value["assertions"][0]["assertion_status"] = status
    not_admitted(record, raw, value)


@pytest.mark.parametrize("field,changed", [("specimen_relation", "unknown"), ("specimen_relation", "other_lesion"),
    ("target_scope", "unknown"), ("target_scope", "other_lesion"), ("basis", "unspecified"),
    ("neoplastic_status", "unknown"), ("role", "imaging_suspicion")])
def test_entity_property_group_cannot_repair_unknown_target_specimen_or_entity(field, changed):
    record, raw, value = entity_value()
    value["assertions"][0][field] = changed
    not_admitted(record, raw, value)


@pytest.mark.parametrize("kind", ["lesion_conflict", "lesion_issue", "global_issue"])
def test_property_link_does_not_clear_actual_source_conflict(kind):
    record, raw, value = entity_value()
    if kind == "lesion_conflict": value["lesions"][0]["assertion_consistency"] = "conflicted"
    if kind == "lesion_issue": value["lesions"][0]["unresolved_issues"] = ["Competing final tumor entities remain unresolved."]
    if kind == "global_issue": value["unresolved_issues"] = ["The entity itself remains conflicted."]
    not_admitted(record, raw, value)


def with_competing_entity(*, assigned=True):
    record, raw, value = entity_value(extra=f"<p>{OTHER}</p>")
    public = cohort_extraction_input(record, raw, version=V5)
    evidence = quoted(public, OTHER)
    other = copy.deepcopy(value["assertions"][0])
    other.update(id="other", diagnosis_mention_raw="Exampleitis", neoplastic_status="non_neoplastic",
        evidence=[evidence], lesion_scope_evidence=[evidence], specimen_scope_evidence=[evidence],
        certainty_wording_evidence=[evidence])
    value["assertions"].append(other)
    value["entity_groups"].append({"entity_id": "e2", "entity_mention_raw": "Exampleitis", "entity_assertion_ids": ["other"]})
    if assigned: value["lesions"][0]["assertion_ids"].append("other")
    return record, raw, value


@pytest.mark.parametrize("assigned", [False, True])
def test_competing_entity_stays_blocking_even_when_a_valid_grade_link_exists(assigned):
    record, raw, value = with_competing_entity(assigned=assigned)
    not_admitted(record, raw, value)


def test_entity_conflict_cannot_be_recast_as_an_attribute_using_another_quote():
    record, raw, value = with_competing_entity()
    value["entity_attribute_links"].append({"attribute_assertion_id": "other", "entity_id": "e1",
        "entity_assertion_id": "a1", "attribute_kind": "grade", "value_raw": "WHO grade II",
        "relation_evidence": copy.deepcopy(value["entity_attribute_links"][0]["relation_evidence"])})
    not_admitted(record, raw, value)


@pytest.mark.parametrize("change", ["no_relation", "missing_parent", "missing_group", "different_entity_name",
    "value_from_other_span", "entity_as_grade", "same_assertion_parent", "grade_as_entity_parent"])
def test_attribute_requires_the_exact_property_and_its_definite_parent(change):
    record, raw, value = entity_value()
    link = value["entity_attribute_links"][0]
    if change == "no_relation": link["relation_evidence"] = []
    if change == "missing_parent": link["entity_assertion_id"] = "absent"
    if change == "missing_group": link["entity_id"] = "absent"
    if change == "different_entity_name": value["entity_groups"][0]["entity_mention_raw"] = "Unrelatedoma"
    if change == "value_from_other_span": link["value_raw"] = "tibial bone"
    if change == "entity_as_grade":
        link["attribute_assertion_id"] = "a1"; link["value_raw"] = "Exampleoma"
    if change == "same_assertion_parent": link["entity_assertion_id"] = "attribute"
    if change == "grade_as_entity_parent":
        value["entity_groups"][0]["entity_assertion_ids"] = ["attribute"]
        link["entity_assertion_id"] = "attribute"
    not_admitted(record, raw, value)


def test_negated_grade_does_not_negate_or_confirm_the_entity():
    text = "The Exampleoma was confirmed, and WHO grade III was explicitly excluded."
    record, raw, value = entity_value(grade_status="negated", attribute_text=text,
        attribute_mention="WHO grade III", value_raw="WHO grade III")
    assert cohort_decision(receipt(record, raw, value)) == "eligible"
    value["assertions"][0]["assertion_status"] = "negated"
    not_admitted(record, raw, value)


def test_negative_tumor_entity_cannot_be_laundered_as_grade_negation():
    text = "Exampleoma was explicitly excluded in the target biopsy."
    record, raw, value = entity_value(grade_status="negated", attribute_text=text,
        attribute_mention="Exampleoma", value_raw="Exampleoma")
    not_admitted(record, raw, value)


def test_explicit_all_grade_entity_negation_remains_an_entity_conflict():
    text = "Pathology ruled out Exampleoma of every grade, including WHO grade II."
    record, raw, value = entity_value(grade_status="negated", attribute_text=text,
        attribute_mention="Exampleoma of every grade, including WHO grade II", value_raw="WHO grade II")
    not_admitted(record, raw, value)


def test_entity_negation_after_its_name_cannot_hide_in_a_pure_grade_mention():
    text = "Exampleoma was ruled out and WHO grade II was not confirmed."
    record, raw, value = entity_value(grade_status="negated", attribute_text=text,
        attribute_mention="WHO grade II", value_raw="WHO grade II")
    not_admitted(record, raw, value)


def test_entity_qualification_after_its_name_is_not_grade_only_uncertainty():
    text = "Exampleoma was suspected and WHO grade II was possible."
    record, raw, value = entity_value(grade_status="qualified", attribute_text=text,
        attribute_mention="WHO grade II", value_raw="WHO grade II")
    not_admitted(record, raw, value)


def test_property_first_clause_does_not_exempt_a_second_negative_entity_clause():
    text = "The WHO grade II classification of Exampleoma was possible, but Exampleoma was ruled out."
    record, raw, value = entity_value(grade_status="qualified", attribute_text=text,
        attribute_mention="WHO grade II", value_raw="WHO grade II")
    not_admitted(record, raw, value)


def test_appositive_grade_does_not_hide_a_later_entity_negation_predicate():
    text = "Exampleoma, WHO grade II, was ruled out."
    record, raw, value = entity_value(grade_status="negated", attribute_text=text,
        attribute_mention="WHO grade II", value_raw="WHO grade II")
    not_admitted(record, raw, value)


@pytest.mark.parametrize("subject", ["it", "the lesion", "the tumor"])
def test_property_scope_cannot_be_inherited_by_an_ambiguous_negative_clause(subject):
    text = f"The WHO grade II classification of Exampleoma was uncertain, but {subject} was ruled out."
    record, raw, value = entity_value(grade_status="qualified", attribute_text=text,
        attribute_mention="WHO grade II", value_raw="WHO grade II")
    not_admitted(record, raw, value)


def test_unknown_primary_origin_needs_independent_definite_bone_location():
    record, raw, value = entity_value(attribute_kind="primary_origin", attribute_text=ORIGIN,
        attribute_mention="primary bone origin", value_raw="primary bone origin")
    assert cohort_decision(receipt(record, raw, value)) == "eligible"
    for relation in ("qualified_bone_origin", "unknown", "explicitly_soft_tissue_origin_with_bone_involvement", "explicitly_secondary_bone_metastasis"):
        changed = copy.deepcopy(value); changed["lesions"][0]["bone_relation"] = relation
        not_admitted(record, raw, changed)
    changed = copy.deepcopy(value)
    changed["lesions"][0]["relation_evidence"] = []
    changed["lesions"][0]["certainty_wording_evidence"] = []
    not_admitted(record, raw, changed)


@pytest.mark.parametrize("text,mention", [
    ("Exampleoma had a confirmed soft tissue origin with secondary invasion of the tibial bone.", "soft tissue origin"),
    ("Exampleoma was a confirmed secondary bone metastasis from another primary site.", "secondary bone metastasis"),
])
def test_explicit_outside_cohort_origin_cannot_be_hidden_as_an_ancillary_property(text, mention):
    record, raw, value = entity_value(attribute_kind="primary_origin", attribute_text=text,
        attribute_mention=mention, value_raw=mention, grade_status="asserted")
    not_admitted(record, raw, value)


def test_qualified_subtype_is_not_a_definite_entity_or_a_source_conflict_override():
    record, raw, value = entity_value(attribute_kind="histologic_subtype", attribute_text=SUBTYPE,
        attribute_mention="epithelioid histologic subtype", value_raw="epithelioid")
    assert cohort_decision(receipt(record, raw, value)) == "eligible"
    value["assertions"][0]["assertion_status"] = "qualified"
    not_admitted(record, raw, value)


def test_uncertain_biological_behavior_does_not_define_the_entity_or_image_labels():
    text = "The biological behavior of Exampleoma remained uncertain."
    record, raw, value = entity_value(attribute_kind="biological_behavior", attribute_text=text,
        attribute_mention="biological behavior", value_raw="biological behavior", grade_status="unresolved")
    result = receipt(record, raw, value)
    assert cohort_decision(result) == "eligible"
    assert result["usable_for_image_answer_support"] is False
    value["assertions"][0]["neoplastic_status"] = "unknown"
    not_admitted(record, raw, value)


def test_a_negated_subtype_relationship_cannot_link_two_conflicting_entities():
    text = "Exampleitis was explicitly not a histologic subtype of Exampleoma."
    record, raw, value = entity_value(attribute_kind="histologic_subtype", attribute_text=text,
        attribute_mention="Exampleitis", value_raw="Exampleitis", grade_status="negated")
    not_admitted(record, raw, value)


def test_property_relation_quote_cannot_be_fabricated_or_spliced_between_locators():
    record, raw, value = entity_value()
    altered = copy.deepcopy(value)
    altered["entity_attribute_links"][0]["relation_evidence"][0]["quote"] = GRADE.replace("Exampleoma", "Unrelatedoma")
    not_admitted(record, raw, altered)
    altered = copy.deepcopy(value)
    public = cohort_extraction_input(record, raw, version=V5)
    location = next(u for u in public["text_units"] if "centered in the tibial bone" in u["text"])
    altered["entity_attribute_links"][0]["relation_evidence"][0]["locator"] = location["locator"]
    not_admitted(record, raw, altered)


def test_entity_grade_separation_never_upgrades_panel_references_to_whole_figures():
    record, raw, value = entity_value()
    raw = raw.replace(b'rid="F1">1</xref>', b'rid="F1">1(A)</xref>')
    raw = raw.replace(b'rid="F2">2</xref>', b'rid="F2">2(B)</xref>')
    record = clinical_record(raw)
    replacement = extraction(record, raw)
    value["lesions"] = replacement["lesions"]
    value["lesions"][0]["assertion_ids"].append("attribute")
    not_admitted(record, raw, value)
