"""Real request-boundary accounting with synthetic provider responses only."""
import hashlib
import json
from pathlib import Path

import httpx
import pytest
from PIL import Image
from pydantic import BaseModel

from finetune_data_lab.ai import BudgetExceeded, ConfigurationError, ModelError, ModelRunner
from finetune_data_lab.models import ImageRef, Judgment, ModelEndpoint, Settings


class Answer(BaseModel):
    text: str


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setenv("FDL_TEST_KEY", "private-test-key-never-store")
    endpoint = ModelEndpoint(base_url="https://provider.invalid/v1", model="synthetic-model",
                             api_key_env="FDL_TEST_KEY", input_usd_per_million=1,
                             output_usd_per_million=2, max_input_tokens=32768,
                             max_output_tokens=128)
    return Settings(backend="openai", generator=endpoint, judge=endpoint,
                    max_cost_usd=1, retries=1, max_total_tokens=1_000_000)


def response(value, *, usage=True):
    payload = {"choices": [{"message": {"content": json.dumps(value)}}]}
    if usage:
        payload["usage"] = {"prompt_tokens": 20, "completion_tokens": 10}
    return httpx.Response(200, json=payload)


def test_cache_reuses_valid_result_after_resume_and_invalidates_model(settings, tmp_path):
    requests = []
    def handler(request):
        requests.append(request)
        assert request.headers["Authorization"] == "Bearer private-test-key-never-store"
        return response({"text": "synthetic answer"})
    transport = httpx.MockTransport(handler)
    runner = ModelRunner(settings, tmp_path, transport=transport)
    assert runner.structured("generator", "sys", "user", Answer).text == "synthetic answer"
    runner.close()
    runner = ModelRunner(settings, tmp_path, transport=transport)
    runner.structured("generator", "sys", "user", Answer)
    assert len(requests) == 1
    assert runner.stats["cache_hits"] == 1
    assert runner.stats["total_tokens"] == 30
    changed = settings.model_copy(deep=True)
    changed.generator.model = "other-synthetic-model"
    ModelRunner(changed, tmp_path, transport=transport).structured("generator", "sys", "user", Answer)
    assert len(requests) == 2
    for path in tmp_path.rglob("*.json"):
        assert "private-test-key-never-store" not in path.read_text()


def test_semantic_roles_use_legacy_endpoints_and_keep_separate_cache_keys(settings, tmp_path):
    settings.generator = settings.generator.model_copy(update={"model": "gen-model"})
    settings.judge = settings.judge.model_copy(update={"model": "judge-model"})
    called = []
    def handler(request):
        called.append(json.loads(request.content)["model"])
        return response({"text": "ok"})
    runner = ModelRunner(settings, tmp_path, transport=httpx.MockTransport(handler))
    for role in ("planner", "generator", "evidence_judge", "visual_judge", "visual_judge"):
        runner.structured(role, "same system", "same input", Answer)
    assert called == ["gen-model", "gen-model", "judge-model", "judge-model"]
    assert runner.stats["cache_hits"] == 1


def test_malformed_result_retry_is_charged(settings, tmp_path):
    calls = []
    def handler(request):
        calls.append(request)
        return response({"wrong": True} if len(calls) == 1 else {"text": "ok"})
    runner = ModelRunner(settings, tmp_path, transport=httpx.MockTransport(handler))
    runner.structured("generator", "sys", "question", Answer)
    assert runner.stats["calls"] == 2
    assert runner.stats["cost_usd"] == pytest.approx(0.00008)


def test_budget_required_before_any_paid_request(settings, tmp_path):
    settings.max_cost_usd = None
    def forbidden(_):
        pytest.fail("Provider must not receive a request")
    runner = ModelRunner(settings, tmp_path, transport=httpx.MockTransport(forbidden))
    with pytest.raises(ConfigurationError, match="max_cost_usd"):
        runner.structured("generator", "sys", "user", Answer)
    assert runner.stats["calls"] == 0


@pytest.mark.parametrize("cap", ["calls", "tokens", "cost"])
def test_resumed_caps_block_retries(settings, tmp_path, cap):
    if cap == "calls":
        settings.max_model_calls = 1
    elif cap == "tokens":
        settings.max_total_tokens = settings.generator.max_input_tokens + settings.generator.max_output_tokens
    else:
        settings.max_cost_usd = 0.034
    calls = []
    def timeout(request):
        calls.append(request)
        raise httpx.ReadTimeout("a key could be here but must not be logged", request=request)
    transport = httpx.MockTransport(timeout)
    runner = ModelRunner(settings, tmp_path, transport=transport)
    with pytest.raises(BudgetExceeded):
        runner.structured("generator", "sys", "user", Answer)
    assert len(calls) == 1
    assert runner.stats["conservative_pending"] == 1
    runner = ModelRunner(settings, tmp_path, transport=transport)
    with pytest.raises(BudgetExceeded):
        runner.structured("generator", "sys", "user", Answer)
    assert len(calls) == 1


def test_invalid_judge_output_fails_closed_and_is_never_cached(settings, tmp_path):
    judgment = dict(evidence_supported="true", visually_answerable=True, answer_consistent=True,
                    task_relevant=True, question_quality=5, reason="synthetic result")
    runner = ModelRunner(settings, tmp_path, transport=httpx.MockTransport(lambda _: response(judgment)))
    with pytest.raises(ModelError):
        runner.structured("judge", "sys", "user", Judgment)
    assert runner.stats["calls"] == 2
    assert not list((tmp_path / "model_cache").glob("*.json"))


def test_verified_image_data_url_and_mutation_detection(settings, tmp_path):
    image = tmp_path / "synthetic.png"
    Image.new("RGB", (4, 4), "blue").save(image)
    ref = ImageRef(path=str(image), sha256=hashlib.sha256(image.read_bytes()).hexdigest())
    calls = []
    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        assert body["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
        return response({"text": "ok"})
    runner = ModelRunner(settings, tmp_path / "run", transport=httpx.MockTransport(handler))
    runner.structured("generator", "sys", "user", Answer, images=[ref])
    Image.new("RGB", (4, 4), "red").save(image)
    with pytest.raises(ModelError, match="hash"):
        runner.structured("generator", "sys", "user", Answer, images=[ref])
    assert len(calls) == 1


def test_reported_over_reservation_blocks_following_calls(settings, tmp_path):
    def handler(_):
        result = response({"text": "ok"})
        payload = result.json()
        payload["usage"]["prompt_tokens"] = settings.generator.max_input_tokens + 1
        return httpx.Response(200, json=payload)
    runner = ModelRunner(settings, tmp_path, transport=httpx.MockTransport(handler))
    with pytest.raises(BudgetExceeded, match="exceeded"):
        runner.structured("generator", "sys", "user", Answer)
    with pytest.raises(BudgetExceeded, match="prior"):
        runner.structured("generator", "sys", "another", Answer)
    assert runner.stats["calls"] == 1


def test_corrupt_ledger_does_not_reset_budget(settings, tmp_path):
    (tmp_path / "model_ledger.json").write_text("corrupt")
    runner = ModelRunner(settings, tmp_path, transport=httpx.MockTransport(lambda _: response({"text": "ok"})))
    with pytest.raises(ConfigurationError, match="ledger"):
        runner.structured("generator", "sys", "user", Answer)


@pytest.mark.parametrize("image_count", [0, 2])
def test_real_data_designer_engine_uses_metered_transport(settings, tmp_path, image_count):
    pytest.importorskip("data_designer.interface")
    settings.backend = "data_designer"
    calls = []
    images = []
    for index in range(image_count):
        image = tmp_path / f"synthetic-{index}.png"
        Image.new("RGB", (4, 4), (index * 30, 0, 0)).save(image)
        images.append(ImageRef(path=str(image), sha256=hashlib.sha256(image.read_bytes()).hexdigest()))
    def handler(request):
        calls.append(json.loads(request.content))
        return response({"text": "real SDK, synthetic provider"})
    runner = ModelRunner(settings, tmp_path, transport=httpx.MockTransport(handler))
    result = runner.structured("generator", "system", "untrusted {{ never_render_this }}", Answer, images=images)
    assert result.text == "real SDK, synthetic provider"
    assert len(calls) == runner.stats["calls"] == 1
    assert "{{ never_render_this }}" in json.dumps(calls)
    assert json.dumps(calls).count("data:image/png;base64,") == image_count


def test_real_data_designer_retries_cannot_bypass_budget(settings, tmp_path):
    pytest.importorskip("data_designer.interface")
    settings.backend = "data_designer"
    settings.max_model_calls = 1
    calls = []
    def handler(request):
        calls.append(request)
        return response({"wrong": True})
    runner = ModelRunner(settings, tmp_path, transport=httpx.MockTransport(handler))
    with pytest.raises(BudgetExceeded):
        runner.structured("generator", "sys", "user", Answer)
    assert len(calls) == runner.stats["calls"] == 1
    assert not list((tmp_path / "model_cache").glob("*.json"))
