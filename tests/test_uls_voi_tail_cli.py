"""Public routing keeps display-only and saved-worker verification separate."""
from pathlib import Path

import pytest

from finetune_data_lab import cli, uls_voi_tail_display as tail, uls_voi_tail_framework as framework


def inputs():
    return ["--acquisition", "source", "--candidates", "candidates.json",
        "--official-split", "split.json", "--benchmark-manifest", "v8.json",
        "--parent-package", "parent", "--seeded-package", "control"]


def test_partial_display_build_retains_partial_exit(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(tail, "build_tail_display", lambda *args: seen.append(args) or {"status": "partial"})
    assert cli.main(["build-uls-voi-tail-display", *inputs(), "--output", "new"]) == 2
    assert seen == [tuple(map(Path, ["source", "candidates.json", "split.json", "v8.json", "parent", "control", "new"]))]
    assert '"partial"' in capsys.readouterr().out


def test_display_verification_passes_the_old_control_explicitly(monkeypatch):
    seen = []
    monkeypatch.setattr(tail, "verify_tail_display", lambda *args: seen.append(args) or {"status": "passed"})
    assert cli.main(["verify-uls-voi-tail-display", "new", *inputs()]) == 0
    assert seen[0][-2:] == (Path("control"), Path("new"))


@pytest.mark.parametrize("saved", [False, True])
def test_saved_preprocessing_verification_cannot_start_workers(monkeypatch, saved):
    seen = []
    def invoke(*args, **kwargs):
        seen.append((args, kwargs))
        return {"status": "passed"}
    def forbidden(*args, **kwargs):
        raise AssertionError("Wrong path could rerun preprocessing or skip it")
    monkeypatch.setattr(framework, "verify_tail_frameworks", invoke if saved else forbidden)
    monkeypatch.setattr(framework, "validate_tail_frameworks", forbidden if saved else invoke)
    argv = ["verify-uls-voi-tail-frameworks", "new", *inputs(), "--processor", "processor",
        "--output", "report", "--trl-python", "trl-python", "--llamafactory-python", "lf-python",
        "--batch-size", "4"]
    assert cli.main(argv + (["--verify-saved"] if saved else [])) == 0
    args, kwargs = seen[0]
    assert args[:9] == tuple(map(Path, ["source", "candidates.json", "split.json", "v8.json",
        "parent", "control", "new", "processor", "report"]))
    assert kwargs["batch_size"] == 4
    if saved:
        assert len(args) == 9 and kwargs["trl_python"] == Path("trl-python")
    else:
        assert args[9:] == (Path("trl-python"), Path("lf-python"))
