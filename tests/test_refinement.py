"""The quality rebuild uses synthetic published input; no model or network."""
import hashlib
import json

import pytest

from finetune_data_lab.claim_quality import ClaimJudgment, GenerationClaim, ProposedQA
from finetune_data_lab.demo import FixtureRunner
from finetune_data_lab.export import export_dataset, verify_export
from finetune_data_lab.models import TaskSpec
from finetune_data_lab.refinement import refine_case_package
from test_claim_export import claim_fixture
from test_claim_quality import settings


class RefinementRunner(FixtureRunner):
    def __init__(self, sample, task, audit):
        super().__init__()
        self.sample, self.task, self.audit = sample, task, audit

    def structured(self, role, system, user, schema, images=None):
        self.calls += 1
        if schema is TaskSpec:
            return TaskSpec.model_validate(self.task)
        if schema is GenerationClaim:
            claims = [c.model_dump(mode="json") for c in self.sample.qa.claims]
            for claim in claims:
                for span in claim["evidence"]:
                    span.pop("start")
                    span.pop("end")
            return GenerationClaim(relevant=True, pairs=[ProposedQA(question=self.sample.qa.question,
                labels=self.sample.qa.labels, claims=claims)])
        if schema is ClaimJudgment:
            return ClaimJudgment.model_validate(self.audit[0]["visual_judgment" if images else "evidence_judgment"])
        raise ValueError("Unexpected synthetic schema")


def parent_package(tmp_path):
    sample, record, metadata, audit = claim_fixture(tmp_path / "fixtures")
    package = tmp_path / "parent"
    export_dataset([sample], [record], package, metadata, audit_records=audit)
    return package, RefinementRunner(sample, metadata["task"], audit)


def inventory(package):
    return {p.relative_to(package).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in package.rglob("*") if p.is_file()}


def test_fixed_source_refinement_is_portable_bounded_resumable_and_does_not_mutate_parent(tmp_path):
    package, runner = parent_package(tmp_path)
    before = inventory(package)
    root = tmp_path / "refined"
    result = refine_case_package(package, settings(), root, target=1, runner=runner)
    assert result["status"] == "complete" and result["accepted_count"] == 1
    assert runner.calls == 4
    assert verify_export(root / "dataset")["schema_version"] == 4
    assert inventory(package) == before
    manifest = json.loads((root / "dataset/manifest.json").read_text())
    provenance = manifest["metadata"]["input_provenance"]
    assert provenance["parent_manifest_sha256"] == before["manifest.json"]
    assert provenance["automatic_source_discovery"] is False
    assert provenance["new_source_download_bytes"] == 0
    assert provenance["parent_accepted_samples_reused"] is False
    resumed = refine_case_package(package, settings(), root, target=1, runner=runner, resume=True)
    assert resumed == result and runner.calls == 4
    with pytest.raises(ValueError, match="Resume requires"):
        refine_case_package(package, settings(), root, target=2, runner=runner, resume=True)


def test_refinement_rejects_invalid_budget_or_source_before_model_calls(tmp_path):
    package, runner = parent_package(tmp_path)
    with pytest.raises(ValueError):
        refine_case_package(package, settings(), tmp_path / "refined", target=0, runner=runner)
    config = settings()
    config.sources.max_records = 1
    with pytest.raises(ValueError, match="isolated"):
        refine_case_package(package, config, package / "new", runner=runner)
    (package / "sources.jsonl").write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        refine_case_package(package, config, tmp_path / "refined", runner=runner)
    assert runner.calls == 0


def test_cli_refinement_reports_partial_as_exit_two(monkeypatch, capsys, tmp_path):
    from finetune_data_lab import cli

    monkeypatch.setattr(cli, "load_settings", lambda _: settings())
    monkeypatch.setattr("finetune_data_lab.refinement.refine_case_package",
                        lambda *args, **kwargs: {"status": "partial", "accepted_count": 0})
    assert cli.main(["refine-cases", str(tmp_path / "parent"), "--run-dir", str(tmp_path / "new")]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "partial"


def test_moved_parent_after_interruption_fails_explicitly_without_empty_publication(tmp_path):
    package, runner = parent_package(tmp_path)
    original = runner.structured

    def interrupted(role, system, user, schema, images=None):
        if schema is GenerationClaim:
            raise RuntimeError("Synthetic interruption")
        return original(role, system, user, schema, images=images)

    runner.structured = interrupted
    root = tmp_path / "refined"
    with pytest.raises(RuntimeError, match="Synthetic interruption"):
        refine_case_package(package, settings(), root, runner=runner)
    moved = tmp_path / "relocated"
    package.rename(moved)
    assert verify_export(moved)["valid"]
    with pytest.raises(ValueError, match="location changed"):
        refine_case_package(moved, settings(), root, runner=runner, resume=True)
    assert not (root / "dataset").exists()


def test_parent_literal_constraints_override_replanning_and_are_rechecked(tmp_path):
    sample, record, metadata, audit = claim_fixture(tmp_path / "fixtures")
    metadata["task"]["include_terms"] = ["shows"]
    metadata["task"]["exclude_terms"] = ["absent forbidden literal"]
    package = tmp_path / "parent"
    export_dataset([sample], [record], package, metadata, audit_records=audit)
    planner_task = metadata["task"] | {"include_terms": [], "exclude_terms": []}
    runner = RefinementRunner(sample, planner_task, audit)
    root = tmp_path / "refined"
    assert refine_case_package(package, settings(), root, runner=runner)["accepted_count"] == 1
    task = json.loads((root / "task.json").read_text())
    assert task["include_terms"] == ["shows"] and task["exclude_terms"] == ["absent forbidden literal"]
    metadata["task"]["include_terms"] = ["not present in source captions"]
    excluded = tmp_path / "excluded-parent"
    export_dataset([sample], [record], excluded, metadata, audit_records=audit)
    excluded_runner = RefinementRunner(sample, planner_task, audit)
    result = refine_case_package(excluded, settings(), tmp_path / "excluded-run", runner=excluded_runner)
    assert result["accepted_count"] == 0 and excluded_runner.calls == 1


def test_untyped_historical_input_is_reported_as_unsupported(tmp_path, monkeypatch):
    package, runner = parent_package(tmp_path)
    monkeypatch.setattr("finetune_data_lab.refinement.verify_export", lambda _: {"schema_version": 1})
    with pytest.raises(ValueError, match="schema 2 or 4"):
        refine_case_package(package, settings(), tmp_path / "refined", runner=runner)
    assert runner.calls == 0
