"""Synthetic, answer-blind localization evaluation and durable budget checks."""
import copy
import hashlib
import json

import pytest

from finetune_data_lab.ai import BudgetExceeded, ModelError
from finetune_data_lab import localization_evaluation as evaluation
from finetune_data_lab.codex_backend import CodexRunner
from finetune_data_lab.localization_benchmark import prepare_localization_benchmark, load_localization_references
from finetune_data_lab.models import Settings
from finetune_data_lab.storage import read_json, write_json
from finetune_data_lab.storage import digest
from test_localization_benchmark import parent_package


VALID = {"bbox": [125, 100, 500, 500], "reason": "A fictional visible region."}


class SyntheticRunner:
    def __init__(self, responses=None, tokens_per_call=20):
        self.responses = list(responses or [VALID, VALID, VALID])
        self.calls = 0
        self.requests = []
        self.tokens_per_call = tokens_per_call
        self.closed = 0

    @property
    def stats(self):
        return {"backend": "fixture", "model_calls": self.calls,
                "total_tokens": self.calls * self.tokens_per_call}

    def structured(self, role, system, user, schema, images=None):
        self.calls += 1
        self.requests.append({"role": role, "system": system, "user": json.loads(user), "images": images})
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return schema.model_validate(copy.deepcopy(response), strict=True)

    def close(self):
        self.closed += 1


class SyntheticCodexLedgerRunner(CodexRunner):
    """Exercise real cache-key/ledger contracts with zero CLI/model/network calls."""
    def __init__(self, config, run):
        self.settings, self.root, self.version = config, run, "synthetic-codex-no-live-calls"
        self.cache, self.ledger_path = run / "agent_cache", run / "codex_usage.json"
        self.ledger = {"backend": "codex", "model_calls": 0, "total_tokens": 0,
            "cache_hits": 0, "cost_usd": None, "attempts": []}

    def structured(self, role, system, user, schema, images=None):
        payload = {"bbox": [600, 600, 800, 800], "reason": "Fictional recorded backend response; no model called."}
        key = digest({"version": self.version, "role": role, "system": system, "user": user,
            "schema": schema.model_json_schema(), "images": [i.sha256 for i in images],
            "model": self.settings.codex_judge_model, "adapter": 1})
        write_json(self.cache / f"{key}.json", payload)
        self.ledger["attempts"].append({"request": key, "role": role, "status": "complete", "accounted": True,
            "usage": [{"input_tokens": 5, "output_tokens": 5}]})
        self.ledger["model_calls"] += 1
        self.ledger["total_tokens"] += 10
        write_json(self.ledger_path, self.ledger)
        return schema.model_validate(payload, strict=True)


def rehash_completion(output):
    completion = read_json(output / "completion.json")
    completion["artifacts"] = evaluation._inventory(output)
    write_json(output / "completion.json", completion)


def recorded_run(tmp_path, monkeypatch):
    prepared = benchmark(tmp_path, monkeypatch)
    output = tmp_path / "evaluation"
    # Configured path is deliberate; this fake implements backend evidence but
    # never starts Codex. Injection-vs-configured is fingerprinted separately.
    monkeypatch.setattr("finetune_data_lab.pipeline.make_runner", SyntheticCodexLedgerRunner)
    report = evaluation.evaluate_localization(prepared, output, settings())
    assert report["metrics"]["mean_iou_all_references"] == 0
    return prepared, output, report


def benchmark(tmp_path, monkeypatch):
    # The frozen synthetic parent has four calibration patients; one multi-object
    # source is excluded without replacement, leaving exactly three plus eight holdout.
    parent = parent_package(tmp_path, monkeypatch, shape="multiple")
    root = tmp_path / "localization-benchmark"
    prepared = prepare_localization_benchmark(parent, root)
    assert prepared["eligible_by_split"] == {"calibration": 3, "holdout": 8}
    return root


def settings(**overrides):
    return Settings(max_model_calls=6, max_total_tokens=200000, retries=1,
                    codex_timeout_seconds=240, **overrides)


def inventory(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def test_frozen_three_reference_run_separates_valid_invalid_abstain_without_truth_leakage(tmp_path, monkeypatch):
    prepared = benchmark(tmp_path, monkeypatch)
    frozen = inventory(prepared)
    refs = load_localization_references(prepared)
    runner = SyntheticRunner([VALID, {"bbox": [-1, 10, 2000, 500], "reason": "Invalid coordinates stay measurable."},
                              {"bbox": None, "reason": "Cannot reliably locate the fictional region."}])
    output = tmp_path / "evaluation"
    report = evaluation.evaluate_localization(prepared, output, settings(), runner_factory=lambda *_: runner)
    assert report["status"] == "complete" and report["validation_mode"] == "fixture"
    assert report["selected_references"] == 3 and report["split"] == "calibration"
    assert report["selected_reference_ids"] == [r["id"] for r in refs]
    metrics = report["metrics"]
    assert metrics["reference_count"] == 3
    assert metrics["valid_count"] == metrics["invalid_count"] == metrics["abstain_count"] == 1
    assert metrics["missing_count"] == metrics["error_count"] == 0
    assert metrics["mean_iou_all_references"] == pytest.approx(1 / 3)
    assert runner.calls == 3 and runner.closed == 1
    assert len(list((output / "responses").glob("*.json"))) == 3
    rows = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
    assert [r["scoring_status"] for r in rows] == ["valid", "invalid", "abstain"]
    assert any(read_json(p)["parsed_response"]["bbox"] == [-1, 10, 2000, 500]
               for p in (output / "responses").glob("*.json"))
    for request in runner.requests:
        assert request["role"] == "visual_judge"
        assert request["system"] == evaluation.SYSTEM
        assert request["user"] == {"question": evaluation.QUESTION}
        text = json.dumps(request["user"], ensure_ascii=False) + request["system"]
        assert all(r["id"] not in text and r["source_id"] not in text and r["patient_group"] not in text for r in refs)
        assert "reference_bbox" not in text and "125" not in text and "500" not in text
        assert len(request["images"]) == 1 and request["images"][0].path in {r["image"] for r in refs}
    controls = report["baselines"]
    assert controls["oracle_reference_replay"]["metrics"]["mean_iou_all_references"] == 1
    assert controls["whole_image"]["metrics"]["rows"][0]["reference_area_coverage"] == 1
    assert controls["whole_image"]["metrics"]["mean_iou_all_references"] < 1
    assert controls["malformed_format"]["metrics"]["invalid_count"] == 3
    assert all(c["clinical_quality_threshold"] is False for c in controls.values())
    assert inventory(prepared) == frozen


def test_completed_resume_changes_no_files_and_creates_no_runner(tmp_path, monkeypatch):
    prepared = benchmark(tmp_path, monkeypatch)
    output = tmp_path / "evaluation"
    runner = SyntheticRunner()
    report = evaluation.evaluate_localization(prepared, output, settings(), runner_factory=lambda *_: runner)
    before = inventory(output)
    def forbidden(*_):
        pytest.fail("Completed localization resume created a model runner")
    assert evaluation.evaluate_localization(prepared, output, settings(), resume=True, runner_factory=forbidden) == report
    assert inventory(output) == before and runner.calls == 3


@pytest.mark.parametrize("change", ["split", "settings", "contract"])
def test_resume_rejects_changed_split_budget_or_implementation_before_model(tmp_path, monkeypatch, change):
    prepared = benchmark(tmp_path, monkeypatch)
    output = tmp_path / "evaluation"
    evaluation.evaluate_localization(prepared, output, settings(), runner_factory=lambda *_: SyntheticRunner())
    split, config = "calibration", settings()
    if change == "split":
        split = "holdout"
    elif change == "settings":
        config.max_model_calls = 7
    else:
        original = evaluation.evaluation_contract
        monkeypatch.setattr(evaluation, "evaluation_contract", lambda: original() | {"version": "changed"})
    with pytest.raises(ValueError, match="identical benchmark"):
        evaluation.evaluate_localization(prepared, output, config, split=split, resume=True,
            runner_factory=lambda *_: pytest.fail("Invalid resume created model"))


def test_budget_limit_keeps_every_reference_in_denominator_and_prediction_audit(tmp_path, monkeypatch):
    prepared = benchmark(tmp_path, monkeypatch)
    config = settings()
    config.max_model_calls = 1
    runner = SyntheticRunner()
    output = tmp_path / "evaluation"
    report = evaluation.evaluate_localization(prepared, output, config, runner_factory=lambda *_: runner)
    assert report["status"] == "partial" and report["stop_reason"] == "model_budget_exhausted"
    assert runner.calls == 1
    assert report["metrics"]["reference_count"] == 3
    assert report["metrics"]["valid_count"] == 1 and report["metrics"]["missing_count"] == 2
    rows = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and sum(r["status"] == "missing" for r in rows) == 2


def test_token_budget_is_persisted_and_does_not_call_remaining_images(tmp_path, monkeypatch):
    prepared = benchmark(tmp_path, monkeypatch)
    config = settings()
    config.max_total_tokens = 20
    runner = SyntheticRunner(tokens_per_call=20)
    report = evaluation.evaluate_localization(prepared, tmp_path / "evaluation", config, runner_factory=lambda *_: runner)
    assert runner.calls == 1 and report["metrics"]["missing_count"] == 2
    assert report["model_usage"]["total_tokens"] == 20


def test_model_failure_is_error_in_fixed_denominator_and_not_implicit_abstention(tmp_path, monkeypatch):
    prepared = benchmark(tmp_path, monkeypatch)
    runner = SyntheticRunner([ModelError("Synthetic SECRET must not appear in report"), VALID, VALID])
    report = evaluation.evaluate_localization(prepared, tmp_path / "evaluation", settings(), runner_factory=lambda *_: runner)
    assert report["status"] == "partial" and runner.calls == 3
    assert report["metrics"]["error_count"] == 1 and report["metrics"]["abstain_count"] == 0
    assert report["metrics"]["reference_count"] == 3 and report["metrics"]["missing_count"] == 0
    assert "SECRET" not in json.dumps(report)


def test_unknown_interrupted_dispatch_is_not_repurchased_on_resume(tmp_path, monkeypatch):
    prepared = benchmark(tmp_path, monkeypatch)
    output = tmp_path / "evaluation"
    runner = SyntheticRunner([RuntimeError("Synthetic kill after dispatch"), VALID, VALID])
    with pytest.raises(RuntimeError, match="Synthetic kill"):
        evaluation.evaluate_localization(prepared, output, settings(), runner_factory=lambda *_: runner)
    assert runner.calls == 1
    state = read_json(output / "state.json")
    assert list(state["slots"].values()).count({}) == 0
    assert sum(s["state"] == "dispatched" for s in state["slots"].values()) == 1
    report = evaluation.evaluate_localization(prepared, output, settings(), resume=True, runner_factory=lambda *_: runner)
    assert runner.calls == 3 and report["unknown_dispatches_not_repurchased"] == 1
    assert report["metrics"]["error_count"] == 1 and report["metrics"]["valid_count"] == 2


def test_response_saved_before_state_commit_is_recovered_without_purchasing_it_again(tmp_path, monkeypatch):
    prepared = benchmark(tmp_path, monkeypatch)
    output = tmp_path / "evaluation"
    runner = SyntheticRunner()
    original = evaluation.write_json
    failed = False
    def crash(path, value):
        nonlocal failed
        if (path.name == "state.json" and not failed
                and any(s["state"] == "complete" for s in value["slots"].values())):
            failed = True
            raise RuntimeError("Synthetic crash after response checkpoint")
        return original(path, value)
    monkeypatch.setattr(evaluation, "write_json", crash)
    with pytest.raises(RuntimeError, match="response checkpoint"):
        evaluation.evaluate_localization(prepared, output, settings(), runner_factory=lambda *_: runner)
    assert runner.calls == 1 and len(list((output / "responses").glob("*.json"))) == 1
    report = evaluation.evaluate_localization(prepared, output, settings(), resume=True, runner_factory=lambda *_: runner)
    assert runner.calls == 3 and report["metrics"]["valid_count"] == 3
    assert report["unknown_dispatches_not_repurchased"] == 0


def test_completed_cache_missing_raw_response_fails_even_if_artifact_inventory_is_rehashed(tmp_path, monkeypatch):
    prepared = benchmark(tmp_path, monkeypatch)
    output = tmp_path / "evaluation"
    evaluation.evaluate_localization(prepared, output, settings(), runner_factory=lambda *_: SyntheticRunner())
    next((output / "responses").glob("*.json")).unlink()
    completion = read_json(output / "completion.json")
    completion["artifacts"] = evaluation._inventory(output)
    write_json(output / "completion.json", completion)
    with pytest.raises(ValueError, match="original parsed response"):
        evaluation.evaluate_localization(prepared, output, settings(), resume=True,
            runner_factory=lambda *_: pytest.fail("Missing cache initialized model"))


def test_unknown_consumption_cannot_reset_saved_budget_on_resume(tmp_path, monkeypatch):
    prepared = benchmark(tmp_path, monkeypatch)
    output = tmp_path / "evaluation"
    runner = SyntheticRunner([RuntimeError("Synthetic interruption"), VALID, VALID])
    with pytest.raises(RuntimeError):
        evaluation.evaluate_localization(prepared, output, settings(), runner_factory=lambda *_: runner)
    with pytest.raises(ValueError, match="accounting was reset"):
        evaluation.evaluate_localization(prepared, output, settings(), resume=True, runner_factory=lambda *_: SyntheticRunner())


def test_schema_keeps_illegal_geometric_boxes_for_scorer_but_requires_structured_types():
    assert evaluation.LocalizationResponse.model_validate({"bbox": [-2, 900, 2, -10], "reason": "fictional"}).bbox == [-2, 900, 2, -10]
    assert evaluation.LocalizationResponse.model_validate({"bbox": None, "reason": "abstain"}).bbox is None
    with pytest.raises(ValueError):
        evaluation.LocalizationResponse.model_validate({"bbox": [True, 1, 2, 3], "reason": "wrong type"})


def test_run_must_be_isolated_and_explicit_resume_required(tmp_path, monkeypatch):
    prepared = benchmark(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="isolated"):
        evaluation.evaluate_localization(prepared, prepared / "evaluation", settings())
    output = tmp_path / "evaluation"
    evaluation.evaluate_localization(prepared, output, settings(), runner_factory=lambda *_: SyntheticRunner())
    with pytest.raises(ValueError, match="use resume"):
        evaluation.evaluate_localization(prepared, output, settings(), runner_factory=lambda *_: pytest.fail("Reused existing run"))


def test_true_backend_bindings_resume_without_initializing_backend_or_mutating_files(tmp_path, monkeypatch):
    prepared, output, report = recorded_run(tmp_path, monkeypatch)
    before = inventory(output)
    monkeypatch.setattr("finetune_data_lab.pipeline.make_runner", lambda *_: pytest.fail("Completed backend resume initialized Codex"))
    assert evaluation.evaluate_localization(prepared, output, settings(), resume=True) == report
    assert inventory(output) == before
    for path in (output / "responses").glob("*.json"):
        assert read_json(path)["backend_evidence"]["mode"] == "codex_cache_attempts_and_inference_events"


def test_resigned_derived_response_cannot_contradict_unchanged_backend_cache_ledger_events(tmp_path, monkeypatch):
    prepared, output, _ = recorded_run(tmp_path, monkeypatch)
    references = load_localization_references(prepared)
    originals = {p.relative_to(output).as_posix(): p.read_bytes() for p in
                 [*(output / "agent_cache").glob("*.json"), output / "codex_usage.json", output / "inference_events.jsonl"]}
    state = read_json(output / "state.json")
    reference = references[0]
    path = evaluation._response_path(output, reference)
    receipt = read_json(path)
    receipt["parsed_response"]["bbox"] = reference["reference_bbox"]
    receipt["response_sha256"] = digest(receipt["parsed_response"])
    write_json(path, receipt)
    slot = state["slots"][reference["id"]]
    slot["prediction"] = evaluation._prediction(reference["id"], receipt["parsed_response"])
    slot["response_sha256"] = receipt["response_sha256"]
    write_json(output / "state.json", state)
    report = read_json(output / "report.json")
    report["metrics"] = evaluation._score(references, state)
    write_json(output / "report.json", report)
    rehash_completion(output)
    with pytest.raises(ValueError, match="actual Codex cache"):
        evaluation.evaluate_localization(prepared, output, settings(), resume=True)
    assert all((output / name).read_bytes() == raw for name, raw in originals.items())


@pytest.mark.parametrize("mode", ["live", "fixture"])
def test_resigned_backend_downgrade_cannot_bypass_original_configured_evidence(tmp_path, monkeypatch, mode):
    prepared, output, _ = recorded_run(tmp_path, monkeypatch)
    identity = read_json(output / "model_provenance.json")
    identity["validation_mode"] = mode
    for model in identity["model_provenance"].values():
        model.update(backend="fixture", model_resolution="fixture")
    write_json(output / "model_provenance.json", identity)
    report = read_json(output / "report.json")
    report.update(identity)
    write_json(output / "report.json", report)
    rehash_completion(output)
    with pytest.raises(ValueError, match="downgraded to fixture"):
        evaluation.evaluate_localization(prepared, output, settings(), resume=True)


@pytest.mark.parametrize("field", ["model_usage", "stop_reason", "model_provenance"])
def test_resigned_completed_report_cannot_change_usage_stop_or_model_identity(tmp_path, monkeypatch, field):
    prepared, output, _ = recorded_run(tmp_path, monkeypatch)
    report = read_json(output / "report.json")
    if field == "model_usage":
        report[field]["model_calls"] = 0
    elif field == "stop_reason":
        report[field] = "pretend_early_stop"
    else:
        report[field]["visual_judge"]["model"] = "forged medical oracle"
    write_json(output / "report.json", report)
    rehash_completion(output)
    with pytest.raises(ValueError, match="completed report"):
        evaluation.evaluate_localization(prepared, output, settings(), resume=True)


def test_resigned_usage_snapshot_cannot_reset_the_unchanged_real_backend_ledger(tmp_path, monkeypatch):
    prepared, output, _ = recorded_run(tmp_path, monkeypatch)
    state = read_json(output / "state.json")
    state["model_usage"]["model_calls"] = 0
    write_json(output / "state.json", state)
    report = read_json(output / "report.json")
    report["model_usage"] = state["model_usage"]
    write_json(output / "report.json", report)
    rehash_completion(output)
    with pytest.raises(ValueError, match="backend ledger and inference events"):
        evaluation.evaluate_localization(prepared, output, settings(), resume=True)
