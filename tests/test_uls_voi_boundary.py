"""Synthetic explicit-policy dispatch, immutable baselines and paired arithmetic."""
import copy
import json
from pathlib import Path

import pytest

from finetune_data_lab import uls_voi_boundary as boundary, uls_voi_quality as legacy
from finetune_data_lab import quality_protocol as engine
from finetune_data_lab.ai import ModelError
from finetune_data_lab.localization_metrics import score_predictions
from finetune_data_lab.storage import digest, read_json, write_json
from test_uls_voi_quality import fixed, settings, RecordedRunner, VALID


@pytest.fixture
def baseline(fixed, tmp_path, monkeypatch):
    root = tmp_path / "baseline"
    legacy.run_quality(*fixed, root, settings(), runner_factory=RecordedRunner)
    monkeypatch.setattr(boundary, "BASELINE_REPORT_SHA256", legacy.batch._hash(root / "report.json"))
    monkeypatch.setattr(boundary, "BASELINE_COMPLETION_SHA256", legacy.batch._hash(root / "completion.json"))
    RecordedRunner.queue = []; RecordedRunner.requests = []
    return root


def run(fixed, baseline, tmp_path, **overrides):
    output = tmp_path / "boundary"
    report = boundary.run_tight_quality(*fixed, output, settings(**overrides), baseline_run=baseline,
        baseline_settings=settings(), runner_factory=RecordedRunner)
    return output, report


def verify(fixed, baseline, output, **overrides):
    return boundary.verify_tight_quality(*fixed, output, settings(**overrides),
        baseline_run=baseline, baseline_settings=settings())


def resign(output):
    d = read_json(output / "completion.json"); d["artifacts"] = legacy._inventory(output)
    write_json(output / "completion.json", d)


def test_exact_uniform_addition_only_and_old_proofs_unchanged(fixed, baseline, tmp_path):
    before = engine.snapshot(baseline)
    old_system = legacy.SYSTEM; old_bytes = Path(legacy.__file__).read_bytes()
    output, report = run(fixed, baseline, tmp_path)
    assert boundary.SYSTEM == old_system + boundary.ADDITION
    assert boundary.QUESTION == legacy.QUESTION
    assert legacy.SYSTEM == old_system and Path(legacy.__file__).read_bytes() == old_bytes
    assert engine.snapshot(baseline) == before
    assert report["version"] == boundary.VERSION and report["training_eligible"] is False
    assert report["paired_comparison"]["reference_count"] == 3
    assert report["paired_comparison"]["engineering_hint"] == "not_improved"
    for request in RecordedRunner.requests:
        assert request["system"] == boundary.SYSTEM
        assert json.loads(request["user"]) == {"question": legacy.QUESTION}
        assert "sample-" not in request["user"] and "baseline" not in request["user"]
        assert Path(request["images"][0].path).stem == request["images"][0].sha256
    oldkeys = {p.name for p in (baseline / "agent_cache").iterdir()}
    newkeys = {p.name for p in (output / "agent_cache").iterdir()}
    assert oldkeys.isdisjoint(newkeys)
    assert verify(fixed, baseline, output)["new_model_calls"] == 0
    legacy.verify_quality(*fixed, baseline, settings())
    assert engine.snapshot(baseline) == before


def test_complete_resume_under_forbidden_runner_constructor_is_readonly(fixed, baseline, tmp_path, monkeypatch):
    output, report = run(fixed, baseline, tmp_path)
    before = engine.snapshot(output)
    def forbidden(*args): raise AssertionError("No constructor on completed recovery")
    # Keep injected origin identical while proving the factory is not called.
    resumed = boundary.run_tight_quality(*fixed, output, settings(), baseline_run=baseline,
        baseline_settings=settings(), resume=True, runner_factory=forbidden)
    assert resumed == report and engine.snapshot(output) == before


def test_completed_resume_detects_baseline_mutation_after_authentication(fixed, baseline, tmp_path, monkeypatch):
    output, _ = run(fixed, baseline, tmp_path)
    original = engine.Protocol._check
    def mutate_after_check(self, *args):
        result = original(self, *args)
        (baseline / "unplanned-after-auth").write_text("synthetic race")
        return result
    monkeypatch.setattr(engine.Protocol, "_check", mutate_after_check)
    with pytest.raises(ValueError, match="protected baseline changed"):
        boundary.run_tight_quality(*fixed, output, settings(), baseline_run=baseline,
            baseline_settings=settings(), resume=True, runner_factory=RecordedRunner)


@pytest.mark.parametrize("response,status", [(VALID | {"bbox": None}, "abstain"),
    (VALID | {"bbox": [-1, 0, 100, 100]}, "invalid"), (ModelError("synthetic"), "error")])
def test_nonvalid_responses_stay_in_paired_denominator(fixed, baseline, tmp_path, response, status):
    RecordedRunner.queue = [response, VALID, VALID]
    output, report = run(fixed, baseline, tmp_path)
    assert report["metrics"][status + "_count"] == 1
    pair = report["paired_comparison"]
    assert pair["reference_count"] == 3 and len(pair["rows"]) == 3
    assert pair["rows"][0]["new_iou_utility"] == pair["rows"][0]["new_coverage_utility"] == 0
    assert pair["rows"][0]["new_area_ratio"] is None
    assert pair["both_valid_conditional"]["pair_count"] == 2
    verify(fixed, baseline, output)


@pytest.mark.parametrize("overrides", [{"max_model_calls": 1}, {"max_total_tokens": 5}])
def test_partial_budget_is_comparable_and_recoverable(fixed, baseline, tmp_path, overrides):
    output, report = run(fixed, baseline, tmp_path, **overrides)
    assert report["status"] == "partial" and report["metrics"]["missing_count"] == 2
    assert report["paired_comparison"]["reference_count"] == 3
    assert report["paired_comparison"]["status_counts"]["new"]["missing"] == 2
    assert report["paired_comparison"]["engineering_hint"] == "not_improved"
    assert report["policy_context"]["operational_budget_changes"]
    verify(fixed, baseline, output, **overrides)


def test_unknown_dispatch_never_buys_replacement(fixed, baseline, tmp_path):
    output = tmp_path / "boundary"; RecordedRunner.queue = [KeyboardInterrupt()]
    with pytest.raises(KeyboardInterrupt):
        boundary.run_tight_quality(*fixed, output, settings(), baseline_run=baseline,
            baseline_settings=settings(), runner_factory=RecordedRunner)
    report = boundary.run_tight_quality(*fixed, output, settings(), baseline_run=baseline,
        baseline_settings=settings(), resume=True, runner_factory=RecordedRunner)
    assert report["unknown_dispatches_not_repurchased"] == 1 and len(RecordedRunner.requests) == 3
    assert report["paired_comparison"]["status_counts"]["new"]["error"] == 1
    verify(fixed, baseline, output)


def test_preconsumption_budget_event_stops_all_remaining_slots(fixed, baseline, tmp_path):
    RecordedRunner.queue = ["before-budget"]
    output, report = run(fixed, baseline, tmp_path)
    assert report["metrics"]["missing_count"] == 3 and report["model_usage"]["model_calls"] == 0
    assert report["paired_comparison"]["coverage_utility_all"]["new"] == 0
    verify(fixed, baseline, output)


def test_known_error_recovery_is_not_reclassified_unknown(fixed, baseline, tmp_path):
    RecordedRunner.queue = [ModelError("synthetic failure"), VALID, VALID]
    output, _ = run(fixed, baseline, tmp_path)
    state = read_json(output / "state.json")
    state["slots"]["sample-000"].pop("prediction"); state["slots"]["sample-000"]["state"] = "dispatched"
    write_json(output / "state.json", state)
    for name in ("completion.json", "report.json", "results.jsonl"): (output / name).unlink()
    count = len(RecordedRunner.requests)
    report = boundary.run_tight_quality(*fixed, output, settings(), baseline_run=baseline,
        baseline_settings=settings(), resume=True, runner_factory=RecordedRunner)
    assert len(RecordedRunner.requests) == count and report["unknown_dispatches_not_repurchased"] == 0
    assert report["rows"][0]["prediction"]["error_reason"] == "model_error"


def test_configured_command_evidence_must_keep_exact_isolation(fixed, baseline, tmp_path, monkeypatch):
    monkeypatch.setattr(legacy, "DetectionCodexRunner", RecordedRunner)
    output = tmp_path / "boundary"
    boundary.run_tight_quality(*fixed, output, settings(), baseline_run=baseline, baseline_settings=settings())
    path = output / "command_evidence.jsonl"
    path.write_text(path.read_text().replace("project_doc_max_bytes=0", "project_doc_max_bytes=99"))
    resign(output)
    with pytest.raises(ValueError, match="isolation policy"):
        verify(fixed, baseline, output)


@pytest.mark.parametrize("stage", ["before_event", "after_response"])
def test_interruption_boundaries_preserve_actual_cache_or_unknown(fixed, baseline, tmp_path, monkeypatch, stage):
    output = tmp_path / "boundary"
    target, name = (engine.InstrumentedRunner, "structured") if stage == "before_event" else (engine.Protocol, "_receipt")
    original = getattr(target, name)
    monkeypatch.setattr(target, name, lambda *args, **kwargs: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        boundary.run_tight_quality(*fixed, output, settings(), baseline_run=baseline,
            baseline_settings=settings(), runner_factory=RecordedRunner)
    monkeypatch.setattr(target, name, original)
    report = boundary.run_tight_quality(*fixed, output, settings(), baseline_run=baseline,
        baseline_settings=settings(), resume=True, runner_factory=RecordedRunner)
    expected = 2 if stage == "before_event" else 3
    assert len(RecordedRunner.requests) == expected
    assert report["metrics"]["valid_count"] == expected
    verify(fixed, baseline, output)


@pytest.mark.parametrize("artifact", ["cache", "attempt", "event", "usage", "response", "comparison", "results"])
def test_resigning_outputs_does_not_erase_actual_proofs(fixed, baseline, tmp_path, artifact):
    output, _ = run(fixed, baseline, tmp_path)
    if artifact == "cache":
        path = next((output / "agent_cache").iterdir()); write_json(path, VALID | {"bbox": [0, 0, 1000, 1000]})
    elif artifact == "attempt":
        path = output / "codex_usage.json"; d = read_json(path); d["attempts"][0]["request"] = "0" * 64; write_json(path, d)
    elif artifact == "event":
        path = output / "inference_events.jsonl"; path.write_text(path.read_text().replace('"model_calls": 1', '"model_calls": 0', 1))
    elif artifact == "usage":
        path = output / "state.json"; d = read_json(path); d["model_usage"]["total_tokens"] = 0; write_json(path, d)
    elif artifact == "response":
        path = next((output / "responses").iterdir()); d = read_json(path); d["parsed_response"]["target_visible"] = False
        d["response_sha256"] = digest(d["parsed_response"]); write_json(path, d)
    elif artifact == "comparison":
        path = output / "report.json"; d = read_json(path); d["paired_comparison"]["engineering_hint"] = "worth_followup_validation"; write_json(path, d)
    else: (output / "results.jsonl").write_text("[]\n")
    resign(output)
    with pytest.raises(ValueError): verify(fixed, baseline, output)


@pytest.mark.parametrize("which", [0, 1, 2, 3, 4])
def test_input_change_prevents_new_calls_or_resume(fixed, baseline, tmp_path, which):
    output, _ = run(fixed, baseline, tmp_path)
    path = fixed[which]; path = path / "unplanned" if path.is_dir() else path
    path.write_text("changed")
    count = len(RecordedRunner.requests)
    with pytest.raises(ValueError):
        boundary.run_tight_quality(*fixed, output, settings(), baseline_run=baseline,
            baseline_settings=settings(), resume=True, runner_factory=RecordedRunner)
    assert len(RecordedRunner.requests) == count


@pytest.mark.parametrize("change", ["hash", "mtime", "mode", "extra"])
def test_baseline_full_inventory_is_bound_even_after_original_verification(fixed, baseline, tmp_path, change):
    output, _ = run(fixed, baseline, tmp_path)
    path = baseline / "report.json"
    if change == "hash": path.write_text(path.read_text() + " ")
    elif change == "mtime":
        import os
        st = path.stat(); os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1))
    elif change == "mode": path.chmod(0o400)
    else: (baseline / "unplanned").write_text("extra")
    with pytest.raises(ValueError): verify(fixed, baseline, output)


def test_baseline_output_alias_and_prompt_mutation_rejected(fixed, baseline, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="isolated"):
        boundary.run_tight_quality(*fixed, baseline / "new", settings(), baseline_run=baseline,
            baseline_settings=settings(), runner_factory=RecordedRunner)
    output, _ = run(fixed, baseline, tmp_path)
    monkeypatch.setattr(boundary, "SYSTEM", boundary.SYSTEM + " changed")
    with pytest.raises(ValueError): verify(fixed, baseline, output)


def test_flags_remain_independent_and_cannot_approve_training(fixed, baseline, tmp_path):
    RecordedRunner.queue = [VALID | {"target_visible": False, "display_adequate": None}, VALID | {"bbox": None}, VALID]
    _, report = run(fixed, baseline, tmp_path)
    assert report["model_flag_inconsistency_count"] == 1
    assert report["paired_comparison"]["rows"][0]["new_model_flags"]["target_visible"] is False
    assert not report["training_eligible"] and not report["paired_comparison"]["causal_prompt_effect_established"]


@pytest.mark.parametrize("overrides", [{"retries": 1}, {"max_model_calls": 10}, {"max_total_tokens": 300001},
                                       {"codex_timeout_seconds": 301}, {"backend": "openai"}])
def test_new_protocol_cannot_expand_budget_or_backend(fixed, baseline, tmp_path, overrides):
    with pytest.raises(ValueError): run(fixed, baseline, tmp_path, **overrides)
    assert not RecordedRunner.requests


@pytest.mark.parametrize("overrides", [{"codex_judge_model": "different-model"},
    {"codex_command": "different-command"}, {"codex_generator_model": "different"},
    {"codex_timeout_seconds": 240}, {"seed": 17}, {"cleaner": "data_juicer"}])
def test_changed_inference_configuration_cannot_masquerade_as_instruction_only(fixed, baseline, tmp_path, overrides):
    with pytest.raises(ValueError, match="inference configuration"):
        run(fixed, baseline, tmp_path, **overrides)
    assert not RecordedRunner.requests


def report(refs, predictions):
    return {"selected_ids": [r["id"] for r in refs], "metrics": score_predictions(refs, predictions),
        "rows": [{"id": r["id"], "response": copy.deepcopy(VALID)} for r in refs],
        "model_provenance": {"visual_judge": {"model": "default unresolved", "model_resolution": "cli_default_unresolved"}},
        "model_usage": {"model_calls": len(predictions)}}


def predictions(refs, boxes):
    return [{"id": r["id"], "status": "abstain"} if b is None else
            {"id": r["id"], "status": "prediction", "answer": json.dumps(b)} for r, b in zip(refs, boxes, strict=True)]


def test_paired_worth_hint_is_not_clinical_or_training_gate(fixed):
    refs = legacy._inputs(*fixed)[0]
    old = report(refs, predictions(refs, [[0, 0, 1000, 1000]] * 3))
    new = report(refs, predictions(refs, [VALID["bbox"]] * 3))
    pair = boundary.paired_comparison(refs, old, new, baseline_fingerprint="synthetic")
    assert pair["engineering_hint"] == "worth_followup_validation"
    assert pair["both_valid_conditional"]["pair_count"] == 3
    assert pair["mean_iou_utility_all"]["delta"] == pytest.approx(0.75)
    assert pair["source_pixel_iou_utility_all"]["delta"] == pytest.approx(0.75)
    assert not pair["training_eligible"] and not pair["independent_medical_or_visual_truth_established"]


def test_mean_gain_cannot_hide_regression_or_missing_pair(fixed):
    refs = legacy._inputs(*fixed)[0]
    old = report(refs, predictions(refs, [[0, 0, 1000, 1000]] * 3))
    new = report(refs, predictions(refs, [VALID["bbox"], VALID["bbox"], None]))
    pair = boundary.paired_comparison(refs, old, new, baseline_fingerprint="synthetic")
    assert pair["mean_iou_utility_all"]["delta"] > 0
    assert pair["engineering_hint"] == "tradeoff" and pair["both_valid_conditional"]["pair_count"] == 2
    assert pair["largest_regression"]["ids"] == [refs[2]["id"]]
    assert pair["largest_coverage_regression"]["ids"] == [refs[2]["id"]]
    assert pair["coverage_utility_all"]["new"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("mutation", ["order", "drop", "reference"])
def test_comparison_requires_identical_selection_and_source_truth(fixed, mutation):
    refs = legacy._inputs(*fixed)[0]
    old = report(refs, predictions(refs, [VALID["bbox"]] * 3)); new = copy.deepcopy(old)
    if mutation == "order": new["selected_ids"].reverse()
    elif mutation == "drop": new["metrics"]["rows"].pop()
    else: new["metrics"]["rows"][0]["reference_bbox"] = [0, 0, 1000, 1000]
    with pytest.raises(ValueError): boundary.paired_comparison(refs, old, new, baseline_fingerprint="synthetic")


def test_epsilon_applies_to_direction_and_mean_hint(fixed, monkeypatch):
    refs = legacy._inputs(*fixed)[0]
    old = report(refs, predictions(refs, [VALID["bbox"]] * 3)); new = copy.deepcopy(old)
    old["metrics"]["rows"][0]["iou"] -= 0.5e-12
    pair = boundary.paired_comparison(refs, old, new, baseline_fingerprint="synthetic")
    assert pair["directions"] == {"tie_within_epsilon": 3}
    assert pair["engineering_hint"] == "not_improved"
