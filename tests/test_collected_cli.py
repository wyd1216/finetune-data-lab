"""CLI wiring uses synthetic results and never starts inference."""
import json

import pytest

from finetune_data_lab import cli
from finetune_data_lab.models import Settings


@pytest.mark.parametrize(("status", "exit_code"), [("partial", 2), ("complete", 0)])
def test_collected_refinement_cli_preserves_paths_and_resume(monkeypatch, capsys, tmp_path, status, exit_code):
    settings = Settings()
    monkeypatch.setattr(cli, "load_settings", lambda _: settings)
    seen = {}

    def rebuild(parent, config, root, *, target, resume):
        seen.update(parent=parent, config=config, root=root, target=target, resume=resume)
        return {"status": status, "accepted_count": 1}

    monkeypatch.setattr("finetune_data_lab.refinement.refine_collected_run", rebuild)
    assert cli.main(["refine-collected", str(tmp_path / "parent"), "--config", "config.yaml",
                     "--run-dir", str(tmp_path / "new"), "--target", "10", "--resume"]) == exit_code
    assert json.loads(capsys.readouterr().out)["status"] == status
    assert seen == {"parent": tmp_path / "parent", "config": settings,
                    "root": tmp_path / "new", "target": 10, "resume": True}
