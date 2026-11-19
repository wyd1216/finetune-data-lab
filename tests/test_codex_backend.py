"""Mock only the CLI boundary; exercise persisted call limits and isolation.

These tests do not invoke a model and are not a live/clinical acceptance check.
"""
import hashlib
import json
from pathlib import Path
import signal
import subprocess
from types import SimpleNamespace

import pytest
from PIL import Image

from finetune_data_lab import codex_backend
from finetune_data_lab.ai import BudgetExceeded, ConfigurationError, ModelError
from finetune_data_lab.codex_backend import CodexRunner, strict_schema
from finetune_data_lab.models import Generation, ImageRef, Judgment, Settings


GENERATION = {"relevant": False, "pairs": []}
JUDGMENT = {"evidence_supported": False, "visually_answerable": False,
            "answer_consistent": False, "task_relevant": False,
            "question_quality": 1, "reason": "Synthetic test rejection."}


@pytest.fixture
def cli(monkeypatch):
    """Replace subprocess execution while retaining the real CLI file contract."""
    scenarios, invocations, kills = [], [], []
    monkeypatch.setattr(codex_backend.shutil, "which", lambda executable: "/mock/bin/codex")
    monkeypatch.setattr(codex_backend.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=0, stdout="codex-cli test-version\n", stderr=""))

    class Process:
        pid = 810123

        def __init__(self, command, **kwargs):
            self.command, self.kwargs = command, kwargs
            self.scenario = scenarios.pop(0) if scenarios else {}
            if self.scenario.get("startup_error"):
                raise OSError("Synthetic subprocess startup failure")
            self.directory = Path(command[command.index("--cd") + 1])
            self.output = Path(command[command.index("--output-last-message") + 1])
            self.returncode = None
            self.communications = 0
            self.capture = {
                "command": command, "kwargs": kwargs,
                "directory": self.directory,
                "files": {p.name: p.read_bytes() for p in self.directory.iterdir()},
                "schema": json.loads(Path(command[command.index("--output-schema") + 1]).read_text()),
            }
            invocations.append(self.capture)

        def communicate(self, prompt=None, timeout=None):
            self.communications += 1
            self.capture["communications"] = self.communications
            if self.communications == 1:
                self.capture["prompt"] = prompt
                self.capture["timeout"] = timeout
                if self.scenario.get("timeout"):
                    raise subprocess.TimeoutExpired(self.command, timeout)
                if self.scenario.get("interrupt"):
                    raise KeyboardInterrupt
                self.returncode = self.scenario.get("returncode", 0)
                if self.scenario.get("write_output", True):
                    self.output.write_text(self.scenario.get("raw", json.dumps(
                        self.scenario.get("response", GENERATION))), encoding="utf-8")
            else:
                self.returncode = -signal.SIGKILL
            event = {"type": "turn.completed", "usage": self.scenario.get(
                "usage", {"input_tokens": 7, "output_tokens": 3})}
            return self.scenario.get("stdout", json.dumps(event) + "\n"), self.scenario.get("stderr", "")

    monkeypatch.setattr(codex_backend.subprocess, "Popen", Process)
    monkeypatch.setattr(codex_backend.os, "killpg", lambda pid, sig: kills.append((pid, sig)))
    return SimpleNamespace(scenarios=scenarios, invocations=invocations, kills=kills)


def image(tmp_path, name, color):
    path = tmp_path / f"{name}.png"
    Image.new("RGB", (8, 8), color).save(path)
    return ImageRef(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def test_structured_schema_requires_nested_default_fields_without_mutating_contract():
    original = Generation.model_json_schema()
    transformed = strict_schema(original)
    assert transformed["required"] == list(transformed["properties"])
    assert transformed["additionalProperties"] is False
    assert transformed["$defs"]["QA"]["required"] == list(transformed["$defs"]["QA"]["properties"])
    assert "default" not in json.dumps(transformed)
    assert original == Generation.model_json_schema()


def test_attaches_ordered_verified_images_with_model_and_removes_api_credentials(cli, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-secret-openai")
    monkeypatch.setenv("CODEX_API_KEY", "synthetic-secret-codex")
    monkeypatch.setenv("CODEX_THREAD_ID", "synthetic-parent-thread")
    first, second = image(tmp_path, "first", "red"), image(tmp_path, "second", "blue")
    runner = CodexRunner(Settings(backend="codex", codex_generator_model="generator-test", retries=0), tmp_path / "run")
    result = runner.structured("generator", "Return a negative decision.", "Synthetic source.", Generation,
                               [second, first])
    assert not result.relevant
    call = cli.invocations[0]
    command = call["command"]
    attached = [Path(command[i + 1]).name for i, value in enumerate(command) if value == "--image"]
    assert [call["files"][name] for name in attached] == [Path(second.path).read_bytes(), Path(first.path).read_bytes()]
    assert command[command.index("--model") + 1] == "generator-test"
    assert command[-1] == "-" and "Synthetic source." in call["prompt"]
    assert call["schema"]["required"] == ["relevant", "pairs"]
    assert not any(key in call["kwargs"]["env"] for key in ("OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_THREAD_ID"))
    assert not call["directory"].exists()


@pytest.mark.parametrize("role,model", [("planner", "gen-test"), ("evidence_judge", "judge-test"),
                                       ("visual_judge", "judge-test")])
def test_semantic_roles_route_to_compatible_model_configuration(cli, tmp_path, role, model):
    runner = CodexRunner(Settings(codex_generator_model="gen-test", codex_judge_model="judge-test", retries=0), tmp_path)
    runner.structured(role, "synthetic instructions", "synthetic input", Generation)
    command = cli.invocations[0]["command"]
    assert command[command.index("--model") + 1] == model
    assert runner.ledger["attempts"][0]["role"] == role


def test_cached_response_reusable_after_resume_but_new_request_obeys_persisted_call_cap(cli, tmp_path):
    settings = Settings(backend="codex", max_model_calls=1, retries=0)
    root = tmp_path / "run"
    first = CodexRunner(settings, root)
    assert not first.structured("generator", "system", "request-a", Generation).relevant
    resumed = CodexRunner(settings, root)
    assert not resumed.structured("generator", "system", "request-a", Generation).relevant
    assert resumed.stats["cache_hits"] == 1 and resumed.stats["model_calls"] == 1
    with pytest.raises(BudgetExceeded, match="invocation limit"):
        resumed.structured("generator", "system", "request-b", Generation)
    assert len(cli.invocations) == 1


def test_reported_token_limit_stops_next_invocation_after_resume(cli, tmp_path):
    root = tmp_path / "run"
    settings = Settings(backend="codex", max_total_tokens=10, retries=0)
    runner = CodexRunner(settings, root)
    runner.structured("generator", "system", "request-a", Generation)
    resumed = CodexRunner(settings, root)
    with pytest.raises(BudgetExceeded, match="token limit"):
        resumed.structured("generator", "system", "request-b", Generation)
    assert resumed.stats["total_tokens"] == 10
    assert len(cli.invocations) == 1


def test_judge_is_a_separate_invocation_without_report_files_or_generator_prompt(cli, tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    (root / "original-report.txt").write_text("SYNTHETIC_REPORT_SENTINEL")
    reference = image(tmp_path, "image", "green")
    settings = Settings(backend="codex", codex_generator_model="generation-model",
                        codex_judge_model="judge-model", retries=0)
    runner = CodexRunner(settings, root)
    runner.structured("generator", "generate", "SYNTHETIC_REPORT_SENTINEL", Generation, [reference])
    cli.scenarios.append({"response": JUDGMENT})
    judgment = runner.structured("judge", "judge using only the attached image", "Question and answer only", Judgment, [reference])
    generator, judge = cli.invocations
    assert not judgment.accepted
    assert generator["directory"] != judge["directory"]
    assert "SYNTHETIC_REPORT_SENTINEL" not in judge["prompt"]
    assert "original-report.txt" not in judge["files"]
    assert not any(b"SYNTHETIC_REPORT_SENTINEL" in data for data in judge["files"].values())
    assert judge["command"][judge["command"].index("--model") + 1] == "judge-model"
    assert not generator["directory"].exists() and not judge["directory"].exists()


@pytest.mark.parametrize("invalid", ["not JSON", '{"relevant": true, "pairs": [{"question": "missing required answer"}]}'])
def test_invalid_structured_outputs_fail_closed_and_consume_retry_calls(cli, tmp_path, invalid):
    cli.scenarios.extend([{"raw": invalid}, {"raw": invalid}])
    runner = CodexRunner(Settings(backend="codex", retries=1), tmp_path / "run")
    with pytest.raises(ModelError, match="invalid structured response"):
        runner.structured("generator", "system", "source", Generation)
    assert runner.stats["model_calls"] == 2
    assert not list(runner.cache.glob("*.json"))
    assert all(attempt["status"] == "failed" for attempt in runner.ledger["attempts"])
    assert all(not invocation["directory"].exists() for invocation in cli.invocations)


def test_timeout_kills_process_group_drains_process_and_removes_temporary_files(cli, tmp_path):
    cli.scenarios.append({"timeout": True})
    runner = CodexRunner(Settings(backend="codex", retries=0, codex_timeout_seconds=1), tmp_path / "run")
    with pytest.raises(ModelError, match="timed out"):
        runner.structured("generator", "system", "source", Generation)
    assert cli.kills == [(810123, signal.SIGKILL)]
    assert cli.invocations[0]["communications"] == 2
    assert not cli.invocations[0]["directory"].exists()
    assert runner.ledger["attempts"][0]["status"] == "timeout"
    assert not list(runner.cache.glob("*.json"))


def test_failed_cli_does_not_expose_stderr_or_accept_a_written_response(cli, tmp_path):
    cli.scenarios.append({"returncode": 1, "stderr": "SYNTHETIC_PRIVATE_ACCOUNT_DETAIL"})
    runner = CodexRunner(Settings(backend="codex", retries=0), tmp_path / "run")
    with pytest.raises(ModelError) as caught:
        runner.structured("generator", "system", "source", Generation)
    assert "SYNTHETIC_PRIVATE_ACCOUNT_DETAIL" not in str(caught.value)
    assert not list(runner.cache.glob("*.json"))
    assert runner.stats["model_calls"] == 1


def test_changed_image_is_rejected_even_if_response_is_cached(cli, tmp_path):
    reference = image(tmp_path, "image", "purple")
    runner = CodexRunner(Settings(backend="codex", retries=0), tmp_path / "run")
    runner.structured("generator", "system", "source", Generation, [reference])
    Path(reference.path).write_bytes(b"changed synthetic image")
    with pytest.raises(ValueError, match="digest changed"):
        runner.structured("generator", "system", "source", Generation, [reference])
    assert len(cli.invocations) == 1


@pytest.mark.parametrize("usage", [None, {}, {"input_tokens": -1, "output_tokens": 3},
                                  {"input_tokens": "7", "output_tokens": 3},
                                  {"input_tokens": True, "output_tokens": 3}])
def test_unknown_or_invalid_usage_is_conservatively_charged_and_blocks_next_call(cli, tmp_path, usage):
    settings = Settings(backend="codex", retries=0, max_total_tokens=100,
                        codex_unknown_usage_tokens=100)
    cli.scenarios.append({"usage": usage})
    runner = CodexRunner(settings, tmp_path / "run")
    runner.structured("generator", "system", "first", Generation)
    assert runner.stats["total_tokens"] == 100
    assert runner.stats["unknown_usage_attempts"] == 1
    assert runner.ledger["attempts"][0]["accounted"]
    assert not runner.ledger["attempts"][0]["usage_known"]
    with pytest.raises(BudgetExceeded, match="token limit"):
        runner.structured("generator", "system", "next", Generation)
    resumed = CodexRunner(settings, tmp_path / "run")
    assert resumed.stats["total_tokens"] == 100
    # A cached validated answer remains usable after the limit is exhausted.
    resumed.structured("generator", "system", "first", Generation)
    assert len(cli.invocations) == 1


@pytest.mark.parametrize("stdout", ['not JSON\n{"type": "thread.started"}\n', 'null\n', '[]\n'])
def test_absent_usage_event_uses_conservative_charge(cli, tmp_path, stdout):
    cli.scenarios.append({"stdout": stdout})
    runner = CodexRunner(Settings(backend="codex", retries=0, codex_unknown_usage_tokens=75), tmp_path / "run")
    runner.structured("generator", "system", "source", Generation)
    assert runner.stats["total_tokens"] == 75
    assert runner.stats["unknown_usage_attempts"] == 1


@pytest.mark.parametrize("known", [True, False])
def test_timeout_accounts_drained_usage_once_and_persists(cli, tmp_path, known):
    scenario = {"timeout": True}
    if not known:
        scenario["stdout"] = ""
    cli.scenarios.append(scenario)
    settings = Settings(backend="codex", retries=0, codex_unknown_usage_tokens=90)
    root = tmp_path / "run"
    runner = CodexRunner(settings, root)
    with pytest.raises(ModelError, match="timed out"):
        runner.structured("generator", "system", "source", Generation)
    expected = 10 if known else 90
    assert runner.stats["total_tokens"] == expected
    assert runner.ledger["attempts"][0]["usage_known"] is known
    assert runner.ledger["attempts"][0]["accounted"]
    resumed = CodexRunner(settings, root)
    assert resumed.stats["total_tokens"] == expected
    assert len(cli.kills) == 1
    assert not list(root.glob("agent-*"))


def test_keyboard_interrupt_kills_and_drains_worker_then_accounts_usage(cli, tmp_path):
    cli.scenarios.append({"interrupt": True})
    root = tmp_path / "run"
    runner = CodexRunner(Settings(backend="codex", retries=0), root)
    with pytest.raises(KeyboardInterrupt):
        runner.structured("generator", "system", "source", Generation)
    assert cli.kills == [(810123, signal.SIGKILL)]
    assert runner.ledger["attempts"][0]["status"] == "interrupted"
    assert runner.stats["total_tokens"] == 10
    assert runner.ledger["attempts"][0]["accounted"]
    assert not list(root.glob("agent-*"))
    assert not list(runner.cache.glob("*.json"))


def test_startup_failure_counts_attempt_without_charging_unstarted_turn(cli, tmp_path):
    cli.scenarios.append({"startup_error": True})
    settings = Settings(backend="codex", retries=0, max_model_calls=1)
    root = tmp_path / "run"
    runner = CodexRunner(settings, root)
    with pytest.raises(ModelError, match="start Codex"):
        runner.structured("generator", "system", "source", Generation)
    assert runner.stats["model_calls"] == 1
    assert runner.stats["total_tokens"] == 0
    assert runner.ledger["attempts"][0]["status"] == "startup_failed"
    resumed = CodexRunner(settings, root)
    assert resumed.stats["total_tokens"] == 0
    with pytest.raises(BudgetExceeded, match="invocation limit"):
        resumed.structured("generator", "system", "source", Generation)
    assert not list(root.glob("agent-*"))


def test_pending_started_attempt_is_charged_once_on_resume(cli, tmp_path):
    settings = Settings(backend="codex", retries=0, codex_unknown_usage_tokens=60,
                        max_total_tokens=60)
    root = tmp_path / "run"
    runner = CodexRunner(settings, root)
    runner.ledger.update(model_calls=1, attempts=[{"request": "interrupted-request",
                         "role": "generator", "attempt": 0, "status": "started"}])
    runner.ledger_path.write_text(json.dumps(runner.ledger))
    resumed = CodexRunner(settings, root)
    assert resumed.stats["total_tokens"] == 60
    assert resumed.stats["unknown_usage_attempts"] == 1
    assert resumed.ledger["attempts"][0]["status"] == "interrupted_unknown_usage"
    assert resumed.ledger["attempts"][0]["accounted"]
    resumed_again = CodexRunner(settings, root)
    assert resumed_again.stats["total_tokens"] == 60
    assert resumed_again.stats["unknown_usage_attempts"] == 1
    with pytest.raises(BudgetExceeded, match="token limit"):
        resumed_again.structured("generator", "system", "source", Generation)
    assert not cli.invocations


@pytest.mark.parametrize("payload", ["invalid JSON", "[]",
    json.dumps({"model_calls": 0, "total_tokens": 0, "cache_hits": 0, "attempts": [None]}),
    json.dumps({"model_calls": -1, "total_tokens": 0, "cache_hits": 0, "attempts": []})])
def test_corrupt_ledger_is_rejected_without_resetting_or_invoking(cli, tmp_path, payload):
    root = tmp_path / "run"
    root.mkdir()
    ledger = root / "codex_usage.json"
    ledger.write_text(payload)
    with pytest.raises(ConfigurationError):
        CodexRunner(Settings(backend="codex"), root)
    assert ledger.read_text() == payload
    assert not cli.invocations
