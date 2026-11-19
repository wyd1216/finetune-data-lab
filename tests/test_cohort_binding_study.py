"""Synthetic development-study orchestration; no model/network acceptance claims."""
import copy
import hashlib
import json

import pytest

from finetune_data_lab.ai import BudgetExceeded
from finetune_data_lab.cohort_binding_study import study_cohort_bindings
from finetune_data_lab.demo import FixtureRunner
from finetune_data_lab.pipeline import build
from finetune_data_lab.storage import read_json
from test_case_cohort import extraction
from test_cohort_integration import source, Runner


class StudyRunner(FixtureRunner):
    def __init__(self, value, *, budget=False):
        super().__init__()
        self.value, self.budget = value, budget

    def structured(self, role, system, user, schema, images=None):
        assert role == "cohort_extractor" and not images
        self.calls += 1
        if self.budget:
            raise BudgetExceeded("synthetic budget")
        return schema.model_validate(self.value, strict=True)


def baseline(tmp_path):
    record, raw, config = source(tmp_path)
    runner = Runner(record, raw)
    runner.value["lesions"][0]["certainty_wording_evidence"] = copy.deepcopy(
        runner.value["assertions"][0]["certainty_wording_evidence"])
    parent = tmp_path / "parent"
    result = build("Synthetic binding study source", config, parent, runner=runner,
                   collector=lambda *_: ([record.model_copy(deep=True)], []), validation_mode="fixture")
    assert result["accepted_count"] == 0
    assert read_json(parent / "dataset/sources.jsonl")["metadata"]["case_cohort"]["decision"]["status"] == "uncertain"
    config.cohort_repair_policy = "evidence_binding_once"
    config.max_model_calls, config.max_total_tokens = 10, 400000
    return parent, config, record.metadata["pmcid"], StudyRunner(extraction(record, raw))


def inventory(path):
    return {p.relative_to(path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in path.rglob("*") if p.is_file()}


def test_fixed_binding_study_has_fresh_cohort_only_no_sft_and_zero_call_resume(tmp_path, monkeypatch):
    parent, config, source_id, runner = baseline(tmp_path)
    before = inventory(parent)
    root = tmp_path / "study"
    result = study_cohort_bindings(parent, config, root, source_ids=[source_id], runner=runner)
    assert result["status"] == "complete" and result["source_count"] == 1
    assert result["after_counts"] == {"eligible": 1}
    assert result["attribution_metrics"]["fresh_initial_counts"] == {"eligible": 1}
    assert result["attribution_metrics"]["repair_attempted_sources"] == []
    assert result["new_training_samples"] == result["qa_generation_calls"] == result["image_downloads"] == 0
    assert runner.calls == 1 and not (root / "dataset").exists()
    assert inventory(parent) == before
    monkeypatch.setattr("finetune_data_lab.pipeline.make_runner", lambda *_: pytest.fail("no new runner"))
    assert study_cohort_bindings(parent, config, root, source_ids=[source_id], runner=runner, resume=True) == result
    assert runner.calls == 1 and inventory(parent) == before


def test_repair_is_distinguished_from_fresh_extraction_success(tmp_path):
    parent, config, source_id, runner = baseline(tmp_path)
    old = read_json(parent / "dataset/sources.jsonl")["metadata"]["case_cohort"]["semantic_extraction"]
    class RepairRunner(StudyRunner):
        def structured(self, role, system, user, schema, images=None):
            assert role == "cohort_extractor" and not images
            self.calls += 1
            return schema.model_validate(old if self.calls == 1 else self.value, strict=True)
    runner = RepairRunner(runner.value)
    result = study_cohort_bindings(parent, config, tmp_path / "study", source_ids=[source_id], runner=runner)
    assert runner.calls == 2
    assert result["after_counts"] == {"eligible": 1}
    assert result["attribution_metrics"]["fresh_initial_counts"] == {"uncertain": 1}
    assert result["attribution_metrics"]["repair_attempted_sources"] == [source_id]
    assert result["attribution_metrics"]["repair_validated_sources"] == [source_id]
    assert not result["sources"][0]["attribution"]["fresh_initial_response_differs_from_historical"]


@pytest.mark.parametrize("mutation", ["empty_records", "changed_result", "changed_parent"])
def test_completed_study_does_not_trust_changed_artifacts(tmp_path, mutation):
    parent, config, source_id, runner = baseline(tmp_path)
    root = tmp_path / "study"
    study_cohort_bindings(parent, config, root, source_ids=[source_id], runner=runner)
    calls = runner.calls
    if mutation == "empty_records":
        (root / "records.json").write_text("[]")
    elif mutation == "changed_result":
        result = read_json(root / "result.json")
        result["new_training_samples"] = 1000
        (root / "result.json").write_text(json.dumps(result))
    else:
        (parent / "invocation.json").write_text("{}")
    with pytest.raises((ValueError, KeyError)):
        study_cohort_bindings(parent, config, root, source_ids=[source_id], runner=runner, resume=True)
    assert runner.calls == calls


def test_binding_study_rejects_old_execution_artifacts_and_bad_scope_or_budget(tmp_path):
    parent, config, source_id, runner = baseline(tmp_path)
    root = tmp_path / "study"
    root.mkdir()
    (root / "decisions.jsonl").write_text("old execution")
    with pytest.raises(ValueError, match="empty"):
        study_cohort_bindings(parent, config, root, source_ids=[source_id], runner=runner)
    for change in ({"max_model_calls": 11}, {"max_total_tokens": 400001}, {"cohort_repair_policy": "off"}):
        altered = config.model_copy(update=change)
        with pytest.raises(ValueError):
            study_cohort_bindings(parent, altered, tmp_path / "new", source_ids=[source_id], runner=runner)
    for ids in ([], [source_id, source_id], ["https://example.invalid"]):
        with pytest.raises(ValueError):
            study_cohort_bindings(parent, config, tmp_path / "new", source_ids=ids, runner=runner)
    assert runner.calls == 0


def test_budget_stop_reports_unevaluated_without_manufacturing_a_decision(tmp_path):
    parent, config, source_id, runner = baseline(tmp_path)
    runner.budget = True
    root = tmp_path / "study"
    result = study_cohort_bindings(parent, config, root, source_ids=[source_id], runner=runner)
    assert result["status"] == "partial" and result["after_counts"] == {"not_evaluated": 1}
    assert result["sources"][0]["after_decision"] is None
    assert result["new_training_samples"] == 0
    assert study_cohort_bindings(parent, config, root, source_ids=[source_id], runner=runner, resume=True) == result
