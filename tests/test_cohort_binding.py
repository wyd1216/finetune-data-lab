"""Synthetic binding repair only: these fixtures are not medical reference truth."""
import copy

import pytest

from finetune_data_lab.case_cohort import (
    BINDING_CASE_COHORT_VERSION as V4, CASE_COHORT_VERSION,
    COHORT_RULES_SHA256_BY_VERSION, binding_diagnostic, binding_issues,
    build_cohort_receipt, cohort_decision, cohort_schema, validate_binding_repair,
    verify_cohort_receipt,
)
from finetune_data_lab.cohort_pipeline import cohort_contract, validate_cohort_contract
from test_case_cohort import prepared, PROVENANCE


def incorrect(value, kind="lesions"):
    value = copy.deepcopy(value)
    parent = "assertions" if kind == "lesions" else "lesions"
    field = "evidence" if parent == "assertions" else "relation_evidence"
    value[kind][0]["certainty_wording_evidence"] = copy.deepcopy(value[parent][0][field])
    return value


@pytest.mark.parametrize("kind", ["assertions", "lesions"])
def test_only_exact_parent_containment_error_can_be_repaired(kind):
    record, raw, fixed = prepared()
    original = incorrect(fixed, kind)
    before = copy.deepcopy(original)
    diagnostic = binding_diagnostic(record, raw, original)
    assert diagnostic["repair_eligible"] and not diagnostic["blocking_reasons"]
    assert binding_issues(record, raw, original) == diagnostic["issues"]
    assert diagnostic["issues"][0]["path"] == [kind, 0, "certainty_wording_evidence", 0]
    validate_binding_repair(record, raw, original, fixed)
    receipt = build_cohort_receipt(record, raw, extraction=fixed, version=V4, model_provenance=PROVENANCE)
    assert cohort_decision(receipt) == "eligible"
    verify_cohort_receipt(record, raw, receipt)
    assert original == before
    assert not receipt["clinical_truth_validated"] and not receipt["semantic_truth_validated"]


@pytest.mark.parametrize("blocker", ["specimen", "qualified", "conflict", "unresolved", "bone_unknown", "relation_missing"])
def test_binding_error_does_not_authorize_fixing_medical_uncertainty(blocker):
    record, raw, fixed = prepared()
    original = incorrect(fixed)
    if blocker == "specimen":
        original["assertions"][0]["specimen_relation"] = "unknown"
    elif blocker == "qualified":
        original["assertions"][0]["assertion_status"] = "qualified"
    elif blocker == "conflict":
        other = copy.deepcopy(original["assertions"][0])
        other.update(id="a2", neoplastic_status="non_neoplastic")
        original["assertions"].append(other)
        original["lesions"][0]["assertion_ids"].append("a2")
    elif blocker == "unresolved":
        original["unresolved_issues"] = ["Synthetic unresolved source conflict"]
    elif blocker == "bone_unknown":
        original["lesions"][0]["bone_relation"] = "unknown"
    else:
        original["lesions"][0]["relation_evidence"] = []
    assert not binding_diagnostic(record, raw, original)["repair_eligible"]
    with pytest.raises(ValueError, match="not_permitted"):
        validate_binding_repair(record, raw, original, fixed)


@pytest.mark.parametrize("mutation", ["category", "certainty", "drop_assertion", "image_set", "explanation", "parent", "other_certainty", "unresolved", "empty_quote", "short_quote"])
def test_repair_cannot_modify_semantics_or_non_erroneous_fields(mutation):
    record, raw, fixed = prepared()
    original = incorrect(fixed)
    if mutation == "category":
        fixed["assertions"][0]["neoplastic_status"] = "non_neoplastic"
    elif mutation == "certainty":
        fixed["assertions"][0]["assertion_status"] = "qualified"
    elif mutation == "drop_assertion":
        fixed["assertions"] = []
    elif mutation == "image_set":
        fixed["lesions"][0]["image_indices"] = [0]
    elif mutation == "explanation":
        fixed["lesions"][0]["semantic_explanation"] = "Different interpretation."
    elif mutation == "parent":
        fixed["lesions"][0]["relation_evidence"][0]["quote"] = "centered in the tibial bone"
    elif mutation == "other_certainty":
        fixed["assertions"][0]["certainty_wording_evidence"][0]["quote"] = "a benign neoplasm"
    elif mutation == "unresolved":
        fixed["unresolved_issues"] = ["new assertion"]
    elif mutation == "empty_quote":
        fixed["lesions"][0]["certainty_wording_evidence"] = []
    else:
        fixed["lesions"][0]["certainty_wording_evidence"][0]["quote"] = "centered in the tibial bone"
    with pytest.raises(ValueError):
        validate_binding_repair(record, raw, original, fixed)


def test_repair_preserves_the_full_existing_parent_including_qualifiers():
    record, raw, fixed = prepared(location="The target lesion is centered in the tibial bone, although its primary origin is not established.")
    original = incorrect(fixed)
    validate_binding_repair(record, raw, original, fixed)
    fixed["lesions"][0]["certainty_wording_evidence"][0]["quote"] = "The target lesion is centered in the tibial bone"
    with pytest.raises(ValueError, match="full_parent"):
        validate_binding_repair(record, raw, original, fixed)


@pytest.mark.parametrize("relation", ["explicitly_soft_tissue_origin_with_bone_involvement", "explicitly_secondary_bone_metastasis"])
def test_known_excluded_source_does_not_buy_a_pure_binding_repair(relation):
    record, raw, value = prepared()
    value = incorrect(value)
    value["lesions"][0]["bone_relation"] = relation
    diagnostic = binding_diagnostic(record, raw, value)
    assert diagnostic["issues"] and not diagnostic["repair_eligible"]
    assert "source_cohort_excluded" in diagnostic["blocking_reasons"]


@pytest.mark.parametrize("mutation", ["not_verbatim", "wrong_locator", "extra_schema_field"])
def test_other_structure_failures_never_trigger_repair(mutation):
    record, raw, value = prepared()
    value = incorrect(value)
    if mutation == "not_verbatim":
        value["lesions"][0]["relation_evidence"][0]["quote"] = "Invented source text"
    elif mutation == "wrong_locator":
        value["lesions"][0]["relation_evidence"][0]["locator"] = "not-a-source-locator"
    else:
        value["unrecognized"] = "not allowed"
    result = binding_diagnostic(record, raw, value)
    assert not result["repair_eligible"] and result["blocking_reasons"]


def test_default_and_historical_contracts_stay_frozen_and_v4_is_opt_in():
    assert CASE_COHORT_VERSION == "source-bone-centered-cohort-3"
    assert COHORT_RULES_SHA256_BY_VERSION[CASE_COHORT_VERSION] == "2cd03fd01f4cbe1b964afbccbc47365118da8a93b371514058ba0a28b1421703"
    policy = "source_reported_bone_centered_tumor"
    old = cohort_contract(policy)
    assert set(old) == {"policy", "version", "execution_version", "schema_sha256", "prompt_sha256", "implementation_sha256", "execution_sha256"}
    assert old["schema_sha256"] == "202dcc80d38e0bc2bc0ddf503af0feb20f53ec66522cd22964708bf95d564cec"
    assert old["prompt_sha256"] == "4d204331b90a0ab13f6ea861cb6bc90f9dbe1e6c06c4a850833eff8c837e0783"
    assert old["implementation_sha256"] == "9e1401075007ebd43d82bd5800a8420c48e8f10b0e79181d476168a53708d042"
    assert old["execution_sha256"] == "a33f2e0ddba1846041e6c91531c01c926cec20d383956c171339e93ae06eee95"
    old.update(implementation_sha256="0" * 64, execution_sha256="1" * 64)
    validate_cohort_contract(old)  # Other frozen historical package identities.
    new = cohort_contract(policy, repair_policy="evidence_binding_once")
    assert new["version"] == V4 and new["max_repair_rounds"] == 1
    assert cohort_schema(V4) is cohort_schema(CASE_COHORT_VERSION)
    validate_cohort_contract(new)
    with pytest.raises(ValueError):
        cohort_contract(policy, version=V4)
    with pytest.raises(ValueError):
        cohort_contract(policy, version=CASE_COHORT_VERSION, repair_policy="evidence_binding_once")
