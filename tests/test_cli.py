"""Shared asset defaults must not change explicit or historical path contracts."""
from pathlib import Path

import pytest

from finetune_data_lab.cli import load_settings, main


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [([], Path("../datasets/benchmarks/vqarad")),
     (["--output", "/controlled/benchmark-v2"], Path("/controlled/benchmark-v2"))],
)
def test_benchmark_prepare_shared_default_and_explicit_override(monkeypatch, capsys, arguments, expected):
    from finetune_data_lab import benchmark

    calls = []

    def prepare(destination, *, seed):
        calls.append((destination, seed))
        return {"status": "prepared"}

    monkeypatch.setattr(benchmark, "prepare_vqarad", prepare)
    assert main(["benchmark", "prepare", *arguments]) == 0
    assert calls == [(expected, 42)]
    assert '"status": "prepared"' in capsys.readouterr().out


def test_load_settings_preserves_historical_relative_manifest_for_resume(tmp_path):
    config = tmp_path / "historical.yaml"
    config.write_text("benchmark_manifest: runs/benchmarks/vqarad/identity_manifest.json\n")
    settings = load_settings(str(config))
    assert settings.benchmark_manifest == "runs/benchmarks/vqarad/identity_manifest.json"
    assert settings.model_dump()["benchmark_manifest"] == settings.benchmark_manifest


def test_discover_lock_prevents_concurrent_collection(tmp_path, monkeypatch, capsys):
    from finetune_data_lab import sources
    from finetune_data_lab.storage import RunLock
    calls = []
    monkeypatch.setattr(sources, "collect_sources", lambda *args: (calls.append(args) or [], []))
    with RunLock(tmp_path):
        code = main(["discover", "--query", "synthetic", "--run-dir", str(tmp_path)])
    assert code != 0 and not calls and not (tmp_path / "discovery.json").exists()
    assert "lock" in capsys.readouterr().err.lower() or code == 1


def test_framework_optional_batch_size_is_forwarded_without_changing_default(monkeypatch, tmp_path):
    from finetune_data_lab import framework_validation
    calls = []
    monkeypatch.setattr(framework_validation, "validate_frameworks",
        lambda *args: calls.append(args) or {"status": "passed"})
    arguments = ["verify-frameworks", str(tmp_path / "package"), "--processor", str(tmp_path / "processor"),
                 "--output", str(tmp_path / "output"), "--max-samples", "1000"]
    assert main(arguments) == 0
    assert calls[-1][-1] is None
    assert main(arguments + ["--batch-size", "16"]) == 0
    assert calls[-1][-1] == 16
