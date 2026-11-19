"""Offline execution, resume and portable audit for one bounded quotation repair."""
import copy
import json

import pytest

from finetune_data_lab.ai import BudgetExceeded, ModelError
from finetune_data_lab.cohort_pipeline import (
    assess_cohort, cohort_contract, prepare_cohort_records, validate_cohort_source,
    verify_cohort_execution, _binding_call, _binding_request, _materialize_binding,
)
from finetune_data_lab.inference import public_model_provenance
from finetune_data_lab.storage import digest, read_json, write_json
from test_case_cohort import extraction
from test_cohort_binding import incorrect
from test_cohort_integration import source


class Scripted:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.calls = 0
        self.consumed_budget = False

    @property
    def stats(self):
        return {"backend": "fixture", "model_calls": self.calls}

    def structured(self, role, system, user, schema, images=None):
        assert role == "cohort_extractor" and not images
        self.requests.append((system, json.loads(user)))
        value = self.responses.pop(0)
        if not isinstance(value, BudgetExceeded) or self.consumed_budget:
            self.calls += 1
        if isinstance(value, BaseException):
            raise value
        return schema.model_validate(copy.deepcopy(value))


def prepared_run(tmp_path, make_responses):
    record, raw, config = source(tmp_path)
    config.cohort_repair_policy = "evidence_binding_once"
    value = extraction(record, raw)
    runner = Scripted(*make_responses(value))
    model = public_model_provenance(config, runner)["cohort_extractor"]
    root = tmp_path / "run"
    prepare_cohort_records([record], config, root, model)
    return record, raw, config, runner, root, model


def execute(context):
    record, _, config, runner, root, model = context
    return assess_cohort(record, config, runner, root, model)


def metadata(config, model):
    return {"cohort_contract": cohort_contract(config.cohort_policy, repair_policy=config.cohort_repair_policy),
            "model_provenance": {"cohort_extractor": model}}


def test_valid_first_response_never_buys_repair(tmp_path):
    context = prepared_run(tmp_path, lambda v: [v])
    assert execute(context) == "eligible"
    record, raw, config, runner, _, model = context
    audit = record.metadata["case_cohort_execution"]
    assert runner.calls == 1 and set(audit["attempts"]) == {"initial"}
    assert not audit["binding_diagnostic"]["repair_eligible"]
    verify_cohort_execution(record, raw, audit)
    assert validate_cohort_source(record, metadata(config, model), require_eligible=True) == [0, 1, 2]


@pytest.mark.parametrize("kind", ["assertions", "lesions"])
def test_exactly_one_repair_has_both_responses_and_resume_has_zero_calls(tmp_path, kind):
    context = prepared_run(tmp_path, lambda v: [incorrect(v, kind), v])
    assert execute(context) == "eligible"
    record, raw, config, runner, root, model = context
    audit = record.metadata["case_cohort_execution"]
    assert runner.calls == 2 and set(audit["attempts"]) == {"initial", "repair"}
    assert audit["binding_diagnostic"]["repair_eligible"]
    assert audit["attempts"]["initial"]["response"] != audit["attempts"]["repair"]["response"]
    assert audit["receipt"]["semantic_extraction"] == audit["attempts"]["repair"]["response"]
    assert runner.requests[1][1]["original_extraction"] == audit["attempts"]["initial"]["response"]
    original = read_json(root / "cohort_progress" / f"{digest(record.id)}.json")
    prepare_cohort_records([record], config, root, model)
    assert execute(context) == "eligible" and runner.calls == 2
    assert read_json(root / "cohort_progress" / f"{digest(record.id)}.json") == original
    verify_cohort_execution(record, raw, audit)


def test_unknown_specimen_plus_wrong_quote_gets_no_repair(tmp_path):
    def responses(value):
        value = incorrect(value)
        value["assertions"][0]["specimen_relation"] = "unknown"
        return [value]
    context = prepared_run(tmp_path, responses)
    assert execute(context) == "uncertain"
    record, _, _, runner, _, _ = context
    assert runner.calls == 1 and set(record.metadata["case_cohort_execution"]["attempts"]) == {"initial"}


def test_repair_cannot_rewrite_medical_semantics_to_get_accepted(tmp_path):
    def responses(value):
        first = incorrect(value)
        value["lesions"][0]["semantic_explanation"] = "New interpretation after revision"
        return [first, value]
    context = prepared_run(tmp_path, responses)
    assert execute(context) == "failed"
    record, raw, config, runner, _, model = context
    audit = record.metadata["case_cohort_execution"]
    assert runner.calls == 2 and audit["error"] == "invalid_repair" and audit["receipt"] is None
    assert audit["repair_error"] == "cohort_binding_repair_semantics_changed"
    assert validate_cohort_source(record, metadata(config, model)) == []
    verify_cohort_execution(record, raw, audit)
    assert execute(context) == "failed" and runner.calls == 2


@pytest.mark.parametrize("stage", ["initial", "repair"])
def test_model_error_is_a_terminal_audited_failure_not_a_new_sample_on_resume(tmp_path, stage):
    context = prepared_run(tmp_path, lambda v: ([incorrect(v)] if stage == "repair" else []) + [ModelError("synthetic failure")])
    assert execute(context) == "failed"
    record, raw, _, runner, _, _ = context
    before = runner.calls
    audit = record.metadata["case_cohort_execution"]
    assert audit["attempts"][stage]["state"] == "model_error"
    assert execute(context) == "failed" and runner.calls == before
    verify_cohort_execution(record, raw, audit)


@pytest.mark.parametrize("stage", ["initial", "repair"])
def test_budget_before_dispatch_retains_partial_and_resumes_only_pending_stage(tmp_path, stage):
    context = prepared_run(tmp_path, lambda v: ([incorrect(v)] if stage == "repair" else []) + [BudgetExceeded("zero dispatch budget"), v])
    with pytest.raises(BudgetExceeded):
        execute(context)
    record, _, config, runner, root, model = context
    audit = record.metadata["case_cohort_execution"]
    assert audit["state"] == "pending" and audit["error"] is None
    assert record.metadata["case_cohort_state"] == "not_evaluated"
    assert audit["attempts"][stage]["state"] == "pending"
    assert validate_cohort_source(record, metadata(config, model)) == []
    prepare_cohort_records([record], config, root, model)
    assert execute(context) == "eligible"
    assert runner.calls == (2 if stage == "repair" else 1)


def test_budget_after_backend_retry_is_not_failed_or_re_purchased(tmp_path):
    context = prepared_run(tmp_path, lambda v: [incorrect(v), BudgetExceeded("budget after an internal retry")])
    record, raw, config, runner, root, model = context
    runner.consumed_budget = True
    with pytest.raises(BudgetExceeded):
        execute(context)
    audit = record.metadata["case_cohort_execution"]
    assert audit["attempts"]["repair"]["state"] == "budget_consumed"
    assert audit["state"] == "pending" and audit["error"] is None
    verify_cohort_execution(record, raw, audit)
    prepare_cohort_records([record], config, root, model)
    before = len(runner.requests)
    with pytest.raises(BudgetExceeded, match="repeat dispatch is forbidden"):
        execute(context)
    assert len(runner.requests) == before


def test_caught_interrupt_during_repair_is_never_re_purchased(tmp_path):
    context = prepared_run(tmp_path, lambda v: [incorrect(v), KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        execute(context)
    record, raw, _, runner, _, _ = context
    assert record.metadata["case_cohort_execution"]["attempts"]["repair"]["state"] == "interrupted"
    assert execute(context) == "failed" and runner.calls == 2
    verify_cohort_execution(record, raw, record.metadata["case_cohort_execution"])


@pytest.mark.parametrize("stage", ["initial", "repair"])
def test_hard_process_death_after_persistent_dispatch_cannot_re_buy(tmp_path, stage):
    context = prepared_run(tmp_path, lambda v: [])
    record, raw, config, runner, root, model = context
    public, request = _binding_request(record, raw, metadata(config, model)["cohort_contract"], model)
    version = request["contract"]["version"]
    _, _, schema, initial_sha = _binding_call(public, version)
    attempts = {"initial": {"state": "dispatched", "request_sha256": initial_sha, "response": None}}
    if stage == "repair":
        original = schema.model_validate(incorrect(extraction(record, raw))).model_dump(mode="json")
        attempts["initial"].update(state="complete", response=original)
        pending = _materialize_binding(record, raw, public, request, attempts)
        _, _, _, sha = _binding_call(public, version, original=original, diagnostic=pending["binding_diagnostic"])
        attempts["repair"] = {"state": "dispatched", "request_sha256": sha, "response": None}
    saved = _materialize_binding(record, raw, public, request, attempts)
    write_json(root / "cohort_progress" / f"{digest(record.id)}.json", saved)
    prepare_cohort_records([record], config, root, model)
    assert execute(context) == "failed" and not runner.requests
    assert record.metadata["case_cohort_execution"]["attempts"][stage]["state"] == "interrupted"


@pytest.mark.parametrize("mutation", ["decision", "diagnostic", "state", "source", "initial", "third_attempt", "request"])
def test_resealed_materialized_audit_cannot_replace_recomputation(tmp_path, mutation):
    context = prepared_run(tmp_path, lambda v: [incorrect(v), v])
    assert execute(context) == "eligible"
    record, raw, _, _, _, _ = context
    bad = copy.deepcopy(record.metadata["case_cohort_execution"])
    if mutation == "decision":
        bad["receipt"]["decision"]["eligible_image_indices"] = [0]
    elif mutation == "diagnostic":
        bad["binding_diagnostic"]["issues"] = []
    elif mutation == "state":
        bad["state"] = "failed"
    elif mutation == "source":
        bad["request"]["source_xml_sha256"] = "0" * 64
    elif mutation == "initial":
        bad["attempts"]["initial"]["response"]["unresolved_issues"] = ["A conflict was removed"]
    elif mutation == "third_attempt":
        bad["attempts"]["repair2"] = copy.deepcopy(bad["attempts"]["repair"])
    else:
        bad["attempts"]["repair"]["request_sha256"] = "0" * 64
    bad["execution_sha256"] = digest({k: v for k, v in bad.items() if k != "execution_sha256"})
    with pytest.raises(ValueError):
        verify_cohort_execution(record, raw, bad)


def test_portable_validator_requires_audit_for_evaluated_but_not_untouched_source(tmp_path):
    context = prepared_run(tmp_path, lambda v: [v])
    record, _, config, _, _, model = context
    assert validate_cohort_source(record, metadata(config, model)) == []
    assert execute(context) == "eligible"
    del record.metadata["case_cohort_execution"]
    with pytest.raises(ValueError, match="execution audit"):
        validate_cohort_source(record, metadata(config, model))
