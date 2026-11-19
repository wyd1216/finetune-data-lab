"""Offline v5 execution, source binding and interruption accounting checks."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from finetune_data_lab.ai import BudgetExceeded, ModelError
from finetune_data_lab.case_cohort import COHORT_POLICY_NAME, cohort_schema
from finetune_data_lab.cohort_pipeline import (
    assess_cohort, cohort_contract, prepare_cohort_records, validate_cohort_contract,
    validate_cohort_source, verify_cohort_execution,
)
from finetune_data_lab.entity_cohort_pipeline import (
    COMPONENT_FILES, entity_call, entity_request, materialize_entity,
)
from finetune_data_lab.export import verify_export
from finetune_data_lab.inference import public_model_provenance
from finetune_data_lab.models import Settings
from finetune_data_lab.pipeline import build
from finetune_data_lab.storage import digest, read_json, write_json
from test_case_cohort import extraction
from test_clinical_pipeline import ClinicalRunner, DESCRIPTION, source
from test_cohort_binding_execution import Scripted


V5 = "source-bone-centered-cohort-5"
SEMANTICS = "entity-attributes-1"


def entity_value(record, raw):
    value = extraction(record, raw)
    value.update(entity_groups=[{"entity_id": "entity1", "entity_mention_raw": "Exampleoma",
                                 "entity_assertion_ids": ["a1"]}], entity_attribute_links=[])
    return cohort_schema(V5).model_validate(value, strict=True).model_dump(mode="json")


def configuration(settings):
    return Settings.model_validate(settings.model_dump() | {
        "cohort_semantics": SEMANTICS, "cohort_repair_policy": "off"}, strict=True)


def prepared(tmp_path, response_factory=lambda value: [value]):
    record, raw, settings = source(tmp_path)
    settings = configuration(settings)
    value = entity_value(record, raw)
    runner = Scripted(*response_factory(copy.deepcopy(value)))
    model = public_model_provenance(settings, runner)["cohort_extractor"]
    root = tmp_path / "run"
    prepare_cohort_records([record], settings, root, model)
    return record, raw, settings, runner, root, model, value


def execute(context):
    record, _, settings, runner, root, model, _ = context
    return assess_cohort(record, settings, runner, root, model)


def metadata(settings, model):
    return {"cohort_contract": cohort_contract(settings.cohort_policy, semantics=SEMANTICS),
            "model_provenance": {"cohort_extractor": model}}


def test_v5_is_opt_in_and_historical_contract_identities_stay_frozen():
    old = cohort_contract(COHORT_POLICY_NAME)
    assert old["version"] == "source-bone-centered-cohort-3"
    assert old["implementation_sha256"] == "9e1401075007ebd43d82bd5800a8420c48e8f10b0e79181d476168a53708d042"
    fourth = cohort_contract(COHORT_POLICY_NAME, repair_policy="evidence_binding_once")
    assert fourth["implementation_sha256"] == "d9a282dbbfc5714237c00530fa87efaf474ee081900d8eac44ae2a3ea31b1617"
    assert fourth["execution_sha256"] == "90c28b13172808e5b779072ddd20106b5704afcaaaec20e540d130c268e53435"
    current = cohort_contract(COHORT_POLICY_NAME, semantics=SEMANTICS)
    assert current == cohort_contract(COHORT_POLICY_NAME, version=V5)
    assert current["version"] == V5 and current["execution_version"] == "source-cohort-execution-3"
    assert current["max_repair_rounds"] == 0 and current["repair_policy"] == "off"
    assert set(current["component_sha256"]) == set(COMPONENT_FILES)
    from finetune_data_lab import entity_cohort_pipeline
    base = Path(entity_cohort_pipeline.__file__).parent
    assert current["component_sha256"] == {
        name: hashlib.sha256((base / name).read_bytes()).hexdigest() for name in COMPONENT_FILES}
    for contract in (old, fourth, current):
        validate_cohort_contract(contract)
    with pytest.raises(ValueError, match="do not support"):
        cohort_contract(COHORT_POLICY_NAME, semantics=SEMANTICS, repair_policy="evidence_binding_once")
    with pytest.raises(ValueError, match="disagree"):
        cohort_contract(COHORT_POLICY_NAME, semantics=SEMANTICS, version=old["version"])


@pytest.mark.parametrize("mutation", ["schema", "prompt", "rules", "missing_component", "bad_component", "unbound_component"])
def test_v5_contract_cannot_drop_new_code_or_schema_identity(mutation):
    contract = cohort_contract(COHORT_POLICY_NAME, semantics=SEMANTICS)
    if mutation in {"schema", "prompt", "rules"}:
        contract[mutation + "_sha256"] = "0" * 64
    elif mutation == "missing_component":
        del contract["component_sha256"]["entity_cohort.py"]
    elif mutation == "bad_component":
        contract["component_sha256"]["entity_cohort_pipeline.py"] = "unbound"
    else:
        contract["component_sha256"]["case_cohort.py"] = "0" * 64
    with pytest.raises(ValueError):
        validate_cohort_contract(contract)


def test_initial_response_and_source_model_schema_are_replayable_without_new_calls(tmp_path):
    context = prepared(tmp_path)
    assert execute(context) == "eligible"
    record, raw, settings, runner, root, model, value = context
    saved = copy.deepcopy(record.metadata["case_cohort_execution"])
    assert runner.calls == 1 and set(saved["attempts"]) == {"initial"}
    assert saved["attempts"]["initial"]["response"] == value
    assert saved["request"]["source_xml_sha256"] == hashlib.sha256(raw).hexdigest()
    assert saved["request"]["model_provenance"] == model
    assert saved["request"]["contract"]["schema_sha256"] == digest(cohort_schema(V5).model_json_schema())
    verify_cohort_execution(record, raw, saved)
    assert validate_cohort_source(record, metadata(settings, model), require_eligible=True) == [0]
    prepare_cohort_records([record], settings, root, model)
    assert execute(context) == "eligible" and runner.calls == 1
    assert record.metadata["case_cohort_execution"] == saved
    assert (tmp_path / "originals" / (hashlib.sha256(raw).hexdigest() + ".xml")).read_bytes() == raw


@pytest.mark.parametrize("mutation", ["response", "request", "model", "decision", "repair", "source"])
def test_response_or_identity_tampering_cannot_survive_rehashed_execution(tmp_path, mutation):
    context = prepared(tmp_path)
    assert execute(context) == "eligible"
    record, raw, _, _, _, _, _ = context
    bad = copy.deepcopy(record.metadata["case_cohort_execution"])
    if mutation == "response":
        bad["attempts"]["initial"]["response"]["assertions"][0]["target_scope"] = "unknown"
    elif mutation == "request":
        bad["attempts"]["initial"]["request_sha256"] = "0" * 64
    elif mutation == "model":
        bad["request"]["model_provenance"]["model"] = "different-model"
    elif mutation == "decision":
        bad["receipt"]["decision"]["eligible_image_indices"] = []
    elif mutation == "repair":
        bad["attempts"]["repair"] = copy.deepcopy(bad["attempts"]["initial"])
    else:
        raw += b"\n"
    bad["execution_sha256"] = digest({key: value for key, value in bad.items() if key != "execution_sha256"})
    with pytest.raises(ValueError):
        verify_cohort_execution(record, raw, bad)


def test_model_error_is_terminal_without_legacy_repair(tmp_path):
    context = prepared(tmp_path, lambda _: [ModelError("synthetic")])
    assert execute(context) == "failed"
    assert execute(context) == "failed"
    record, _, settings, runner, _, model, _ = context
    assert runner.calls == 1 and record.metadata["case_cohort_error"] == "model_error"
    assert validate_cohort_source(record, metadata(settings, model)) == []


def test_oversized_input_is_audited_without_any_model_attempt(tmp_path, monkeypatch):
    from finetune_data_lab import case_cohort
    context = prepared(tmp_path, lambda _: [])
    def oversized(*_, **__):
        raise ValueError("cohort_text_limit_exceeded")
    monkeypatch.setattr(case_cohort, "cohort_extraction_input", oversized)
    assert execute(context) == "failed" and context[3].calls == 0
    saved = context[0].metadata["case_cohort_execution"]
    assert saved["attempts"] == {} and saved["error"] == "input_limit"
    verify_cohort_execution(context[0], context[1], saved)


def test_keyboard_interruption_is_recorded_and_never_repurchased(tmp_path):
    context = prepared(tmp_path, lambda _: [KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        execute(context)
    record, raw, settings, runner, root, model, _ = context
    assert record.metadata["case_cohort_execution"]["attempts"]["initial"]["state"] == "interrupted"
    prepare_cohort_records([record], settings, root, model)
    assert execute(context) == "failed" and runner.calls == 1
    verify_cohort_execution(record, raw, record.metadata["case_cohort_execution"])


def test_hard_kill_dispatch_marker_fails_closed_without_new_call(tmp_path):
    context = prepared(tmp_path, lambda _: [])
    record, raw, settings, runner, root, model, _ = context
    contract = cohort_contract(settings.cohort_policy, semantics=SEMANTICS)
    public, request = entity_request(record, raw, contract, model)
    _, _, _, checksum = entity_call(public, contract)
    pending = materialize_entity(record, raw, public, request,
        {"initial": {"request_sha256": checksum, "state": "dispatched", "response": None}})
    write_json(root / "cohort_progress" / (digest(record.id) + ".json"), pending)
    assert execute(context) == "failed" and runner.calls == 0
    assert record.metadata["case_cohort_error"] == "model_interrupted"


def test_unused_budget_stop_can_resume_but_consumed_dispatch_cannot(tmp_path):
    retry_root = tmp_path / "retry"
    retry_root.mkdir()
    retry = prepared(retry_root, lambda value: [BudgetExceeded("before dispatch"), value])
    with pytest.raises(BudgetExceeded):
        execute(retry)
    assert retry[3].calls == 0
    assert execute(retry) == "eligible" and retry[3].calls == 1
    consumed_root = tmp_path / "consumed"
    consumed_root.mkdir()
    consumed = prepared(consumed_root, lambda value: [BudgetExceeded("after attempted dispatch"), value])
    consumed[3].consumed_budget = True
    with pytest.raises(BudgetExceeded):
        execute(consumed)
    with pytest.raises(BudgetExceeded, match="repeat dispatch"):
        execute(consumed)
    assert consumed[3].calls == 1
    assert consumed[0].metadata["case_cohort_state"] == "not_evaluated"


def test_invalid_response_preserves_raw_object_and_is_terminal(tmp_path):
    context = prepared(tmp_path)
    runner = context[3]
    raw_value = context[-1] | {"unsupported_generated_field": "retain this raw response"}
    class Response:
        def model_dump(self, **_):
            return copy.deepcopy(raw_value)
    def invalid(*_, **__):
        runner.calls += 1
        return Response()
    runner.structured = invalid
    assert execute(context) == "failed"
    assert execute(context) == "failed" and runner.calls == 1
    saved = context[0].metadata["case_cohort_execution"]
    assert saved["error"] == "invalid_extraction" and saved["attempts"]["initial"]["response"] == raw_value
    verify_cohort_execution(context[0], context[1], saved)


def test_validator_error_is_specific_bounded_and_recomputed_without_source_dump(tmp_path, monkeypatch):
    from finetune_data_lab import case_cohort
    context = prepared(tmp_path)
    def invalid(*_, **__):
        raise ValueError("cohort_attribute_value_mismatch: NEVER_DUMP_THIS_SOURCE_TEXT")
    monkeypatch.setattr(case_cohort, "build_cohort_receipt", invalid)
    assert execute(context) == "failed"
    saved = context[0].metadata["case_cohort_execution"]
    assert saved["error"] == "cohort_attribute_value_mismatch"
    assert "NEVER_DUMP_THIS_SOURCE_TEXT" not in json.dumps(saved)
    assert saved["attempts"]["initial"]["response"] == context[-1]
    verify_cohort_execution(context[0], context[1], saved)
    assert execute(context) == "failed" and context[3].calls == 1


def test_v5_full_single_image_pipeline_delivers_schema5_and_zero_call_resume(tmp_path):
    record, raw, old_settings = source(tmp_path)
    settings = configuration(old_settings)
    settings.generation_policy = "conservative-revision-1"
    class EntityRunner(ClinicalRunner):
        def structured(self, role, system, user, schema, images=None):
            if role != "cohort_extractor":
                return super().structured(role, system, user, schema, images=images)
            assert schema is cohort_schema(V5) and not images
            self.calls += 1
            self.requests.append({"role": role, "system": system, "payload": json.loads(user),
                                  "schema": schema, "images": []})
            return schema.model_validate(entity_value(record, raw), strict=True)
    runner = EntityRunner(record, raw)
    root = tmp_path / "production"
    collector = lambda *_: ([record.model_copy(deep=True)], [])
    result = build(DESCRIPTION, settings, root, runner=runner, collector=collector, validation_mode="fixture")
    assert result["accepted_count"] == 1 and result["status"] == "complete"
    manifest = read_json(root / "dataset/manifest.json")
    assert manifest["schema_version"] == 5
    assert manifest["metadata"]["cohort_contract"]["version"] == V5
    assert manifest["metadata"]["generation_contract"]["qa_contract"] == "image-claims-2"
    assert verify_export(root / "dataset")["valid"]
    assert [r["role"] for r in runner.requests] == [
        "planner", "cohort_extractor", "generator", "evidence_judge", "visual_judge"]
    count = runner.calls
    def forbidden(*_):
        pytest.fail("completed v5 build recollected")
    assert build(DESCRIPTION, settings, root, runner=runner, collector=forbidden,
                 resume=True, validation_mode="fixture") == result
    assert runner.calls == count
    for name in ("trl/train.jsonl", "llamafactory/train.jsonl"):
        assert "entity_groups" not in (root / "dataset" / name).read_text()
        assert "Exampleoma" not in (root / "dataset" / name).read_text()
