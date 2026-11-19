"""CLI and configuration boundaries of source audit and binding study."""
import json

import pytest
from pydantic import ValidationError

from finetune_data_lab import cli
from finetune_data_lab.models import Settings


def test_optional_binding_repair_does_not_change_legacy_settings():
    assert "cohort_repair_policy" not in Settings().model_dump(mode="json")
    with pytest.raises(ValidationError, match="enabled cohort"):
        Settings(cohort_repair_policy="evidence_binding_once")


@pytest.mark.parametrize("status,exit_code", [("complete", 0), ("partial", 2)])
def test_metadata_cli_is_separate_from_generation(monkeypatch, tmp_path, capsys, status, exit_code):
    import finetune_data_lab.bone_source_audit as audit
    config = tmp_path / "metadata.yaml"
    config.write_text("sources: [eay131]\n")
    seen = {}
    def run(settings, output, resume=False, *, continue_from=None):
        seen.update(output=output, resume=resume, continue_from=continue_from)
        return {"status": status, "model_calls": 0}
    monkeypatch.setattr(audit, "audit_bone_sources", run)
    assert cli.main(["audit-bone-sources", "--config", str(config), "--output", str(tmp_path / "out"),
                     "--resume", "--continue-from", str(tmp_path / "parent")]) == exit_code
    assert seen["continue_from"] == tmp_path / "parent"
    assert seen == {"output": tmp_path / "out", "resume": True, "continue_from": tmp_path / "parent"}
    assert json.loads(capsys.readouterr().out)["model_calls"] == 0


def test_binding_cli_passes_development_source_selection(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "load_settings", lambda _: Settings())
    seen = {}
    def run(parent, settings, root, *, source_ids, resume):
        seen.update(parent=parent, root=root, source_ids=source_ids, resume=resume)
        return {"status": "complete", "new_training_samples": 0}
    monkeypatch.setattr("finetune_data_lab.cohort_binding_study.study_cohort_bindings", run)
    assert cli.main(["study-cohort-bindings", str(tmp_path / "parent"), "--run-dir", str(tmp_path / "out"),
                     "--source-id", "PMC123", "--resume"]) == 0
    assert seen == {"parent": tmp_path / "parent", "root": tmp_path / "out", "source_ids": ["PMC123"], "resume": True}
    assert json.loads(capsys.readouterr().out)["new_training_samples"] == 0
