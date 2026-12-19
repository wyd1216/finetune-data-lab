"""Tests for PR-1b accounting, ModelEndpoint compatibility, Gemini dialect, offline estimator, and _Gateway."""
from __future__ import annotations

import json
import sys
import time

import httpx
import pytest
from pydantic import BaseModel, ValidationError

from finetune_data_lab.ai import (
    BudgetExceeded,
    ConfigurationError,
    ModelError,
    ModelRunner,
    _Gateway,
    estimate_request_tokens,
    estimate_text_tokens,
    reconcile_provider_usage,
)
from finetune_data_lab.models import ModelEndpoint, Settings


class Answer(BaseModel):
    text: str


BASELINE_ENDPOINT_KEYS = {
    "base_url",
    "model",
    "api_key_env",
    "input_usd_per_million",
    "output_usd_per_million",
    "max_output_tokens",
    "max_input_tokens",
    "image_input_token_reservation",
    "timeout_seconds",
}


def _endpoint(**overrides) -> ModelEndpoint:
    base = dict(
        base_url="https://provider.invalid/v1",
        model="synthetic-model",
        api_key_env="FDL_TEST_KEY",
        input_usd_per_million=4.0,
        output_usd_per_million=20.0,
        max_input_tokens=32768,
        max_output_tokens=256,
    )
    base.update(overrides)
    return ModelEndpoint(**base)


def test_model_endpoint_default_dump_byte_identical_to_7388ffd():
    ep = ModelEndpoint(
        base_url="https://provider.invalid/v1",
        model="synthetic-model",
        api_key_env="FDL_TEST_KEY",
        input_usd_per_million=1.0,
        output_usd_per_million=2.0,
    )
    dumped = ep.model_dump(mode="json")
    assert set(dumped.keys()) == BASELINE_ENDPOINT_KEYS
    expected = {
        "base_url": "https://provider.invalid/v1",
        "model": "synthetic-model",
        "api_key_env": "FDL_TEST_KEY",
        "input_usd_per_million": 1.0,
        "output_usd_per_million": 2.0,
        "max_output_tokens": 2048,
        "max_input_tokens": 32768,
        "image_input_token_reservation": 8192,
        "timeout_seconds": 60,
    }
    assert json.dumps(dumped, sort_keys=True, separators=(",", ":")) == json.dumps(
        expected, sort_keys=True, separators=(",", ":")
    )
    # Non-default values are emitted explicitly.
    custom = _endpoint(
        cached_input_usd_per_million=0.2,
        cache_write_usd_per_million=5.0,
        batch_discount=0.5,
        provider_dialect="anthropic",
        transport_mode="async_pool",
        max_concurrency=4,
        ledger_backend="sqlite-wal-v1",
    ).model_dump(mode="json")
    assert custom["cached_input_usd_per_million"] == 0.2
    assert custom["cache_write_usd_per_million"] == 5.0
    assert custom["batch_discount"] == 0.5
    assert custom["provider_dialect"] == "anthropic"
    assert custom["transport_mode"] == "async_pool"
    assert custom["max_concurrency"] == 4
    assert custom["ledger_backend"] == "sqlite-wal-v1"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_concurrency": 0},
        {"max_concurrency": -3},
        {"max_concurrency": 65},
        {"batch_discount": 0.0},
        {"batch_discount": -0.5},
        {"batch_discount": 1.1},
        {"cached_input_usd_per_million": -0.01},
        {"cache_write_usd_per_million": -1.0},
        {"provider_dialect": "unknown"},
        {"transport_mode": "invalid"},
        {"ledger_backend": "csv"},
    ],
)
def test_model_endpoint_rejects_invalid_new_fields(kwargs):
    with pytest.raises(ValidationError):
        _endpoint(**kwargs)


def test_openai_cached_token_reconciliation_exact_0004300(monkeypatch, tmp_path):
    monkeypatch.setenv("FDL_TEST_KEY", "synthetic-key")
    ep = _endpoint(cached_input_usd_per_million=0.2)
    settings = Settings(backend="openai", generator=ep, judge=ep, max_cost_usd=1.0, retries=0)

    def handler(_):
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"text": "ok"})}}],
                "usage": {
                    "prompt_tokens": 2000,
                    "completion_tokens": 100,
                    "prompt_tokens_details": {"cached_tokens": 1500},
                },
            },
        )

    runner = ModelRunner(settings, tmp_path, transport=httpx.MockTransport(handler))
    try:
        res = runner.structured("generator", "sys", "user", Answer)
        assert res.text == "ok"
        # (500 * 4.0 + 1500 * 0.2 + 100 * 20.0) / 1e6 = 0.004300
        assert runner.stats["cost_usd"] == pytest.approx(0.004300, abs=1e-12)
        ledger = json.loads((tmp_path / "model_ledger.json").read_text())
        assert ledger["attempts"][0]["reconciled"] is True
        assert ledger["attempts"][0]["cached_input_tokens"] == 1500
    finally:
        runner.close()


def test_openai_batch_discount_applied_to_reconciliation():
    ep = _endpoint(cached_input_usd_per_million=0.2, batch_discount=0.5)
    rec = reconcile_provider_usage(
        {
            "prompt_tokens": 2000,
            "completion_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 1500},
        },
        ep,
    )
    assert rec["reconciled"] is True
    assert rec["cost_usd"] == pytest.approx(0.002150, abs=1e-12)


def test_anthropic_native_cache_reconciliation(monkeypatch, tmp_path):
    monkeypatch.setenv("FDL_TEST_KEY", "synthetic-key")
    ep = _endpoint(
        provider_dialect="anthropic",
        input_usd_per_million=4.0,
        output_usd_per_million=20.0,
        cached_input_usd_per_million=0.4,
        # Default cache_write rate = 1.25 * 4.0 = 5.0
    )
    settings = Settings(backend="openai", generator=ep, judge=ep, max_cost_usd=1.0, retries=0)

    def handler(_):
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"text": "ok"})}}],
                "usage": {
                    "input_tokens": 500,
                    "cache_creation_input_tokens": 1000,
                    "cache_read_input_tokens": 2000,
                    "output_tokens": 100,
                },
            },
        )

    runner = ModelRunner(settings, tmp_path, transport=httpx.MockTransport(handler))
    try:
        runner.structured("generator", "sys", "user", Answer)
        # (500*4 + 1000*5 + 2000*0.4 + 100*20) / 1e6 = (2000 + 5000 + 800 + 2000) / 1e6 = 0.0098
        assert runner.stats["cost_usd"] == pytest.approx(0.0098, abs=1e-12)
        assert runner.stats["input_tokens"] == 3500
        ledger = json.loads((tmp_path / "model_ledger.json").read_text())
        entry = ledger["attempts"][0]
        assert entry["reconciled"] is True
        assert entry["cache_write_tokens"] == 1000
        assert entry["cached_input_tokens"] == 2000
    finally:
        runner.close()


@pytest.mark.parametrize(
    "bad_usage",
    [
        {"prompt_tokens": -1, "completion_tokens": 10},
        {"prompt_tokens": 10, "completion_tokens": -5},
        {"prompt_tokens": True, "completion_tokens": 5},
        {"prompt_tokens": 100, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 101}},
        {"prompt_tokens": 100, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": -1}},
        {"prompt_tokens": 100, "completion_tokens": 5, "prompt_tokens_details": "bad"},
        {"input_tokens": 10, "output_tokens": 5},  # checked below with anthropic mismatch case too
    ],
)
def test_reconcile_rejects_invalid_or_negative_usage(bad_usage):
    ep = _endpoint(cached_input_usd_per_million=0.2)
    if "input_tokens" in bad_usage:
        # Anthropic shape on OpenAI endpoint is accepted only when explicit Anthropic keys are given without prompt_tokens.
        rec = reconcile_provider_usage(bad_usage, ep)
        assert rec["dialect"] == "anthropic"
        return
    with pytest.raises(ValueError):
        reconcile_provider_usage(bad_usage, ep)


def test_ledger_retains_full_reservation_on_negative_or_cached_gt_prompt(monkeypatch, tmp_path):
    monkeypatch.setenv("FDL_TEST_KEY", "synthetic-key")
    ep = _endpoint(cached_input_usd_per_million=0.2, max_input_tokens=1000, max_output_tokens=200)
    settings = Settings(backend="openai", generator=ep, judge=ep, max_cost_usd=1.0, retries=0)

    def handler(_):
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"text": "ok"})}}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": 150},
                },
            },
        )

    runner = ModelRunner(settings, tmp_path, transport=httpx.MockTransport(handler))
    try:
        runner.structured("generator", "sys", "user", Answer)
        assert runner.stats["conservative_pending"] == 1
        assert runner.stats["total_tokens"] == 1200
        ledger = json.loads((tmp_path / "model_ledger.json").read_text())
        assert ledger["attempts"][0]["reconciled"] is False
    finally:
        runner.close()


def test_anthropic_endpoint_rejects_openai_prompt_tokens_usage():
    ep = _endpoint(provider_dialect="anthropic")
    with pytest.raises(ValueError, match="Anthropic endpoint received OpenAI"):
        reconcile_provider_usage({"prompt_tokens": 10, "completion_tokens": 5}, ep)


def test_gateway_0ms_rtt_loopback_throughput_exceeds_20_rps(monkeypatch, tmp_path):
    monkeypatch.setenv("FDL_TEST_KEY", "synthetic-key")
    ep = _endpoint(max_input_tokens=32768, max_output_tokens=128)
    settings = Settings(backend="openai", generator=ep, judge=ep, max_cost_usd=10.0, retries=0)

    def handler(_):
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"text": "ok"})}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    runner = ModelRunner(settings, tmp_path, transport=httpx.MockTransport(handler))
    n = 30
    body = {
        "model": ep.model,
        "max_tokens": 128,
        "messages": [{"role": "user", "content": "hi"}],
    }
    try:
        start = time.monotonic()
        with httpx.Client(follow_redirects=False, trust_env=False) as client:
            for i in range(n):
                with _Gateway(runner, "generator", ep, f"req-{i}") as gw:
                    resp = client.post(f"{gw.url}/chat/completions", json=body, timeout=5)
                    assert resp.status_code == 200
        elapsed = time.monotonic() - start
        rps = n / elapsed
        assert rps > 20.0, f"Expected >20 req/s with poll_interval=0.01, got {rps:.2f} req/s ({elapsed:.3f}s)"
    finally:
        runner.close()


def test_gateway_handles_non_json_5xx_without_json_decode_crash(monkeypatch, tmp_path):
    monkeypatch.setenv("FDL_TEST_KEY", "synthetic-key")
    ep = _endpoint()
    settings = Settings(backend="openai", generator=ep, judge=ep, max_cost_usd=10.0, retries=0)

    def handler(_):
        return httpx.Response(502, text="<html>Bad Gateway</html>", headers={"Content-Type": "text/html"})

    runner = ModelRunner(settings, tmp_path, transport=httpx.MockTransport(handler))
    body = {"model": ep.model, "max_tokens": 128, "messages": [{"role": "user", "content": "hi"}]}
    try:
        with httpx.Client(follow_redirects=False, trust_env=False) as client:
            with _Gateway(runner, "generator", ep, "req-502") as gw:
                resp = client.post(f"{gw.url}/chat/completions", json=body, timeout=5)
                assert resp.status_code == 502
                data = resp.json()
                assert data["error"]["type"] == "provider_error"
                assert "502" in data["error"]["message"]
                assert gw.error is None
        with pytest.raises(ModelError, match="exhausted"):
            runner.structured("generator", "sys", "user", Answer)
    finally:
        runner.close()


def test_gemini_payload_omits_temperature_and_maps_max_output_tokens(monkeypatch, tmp_path):
    monkeypatch.setenv("FDL_TEST_KEY", "synthetic-key")
    ep = _endpoint(provider_dialect="gemini", max_output_tokens=512)
    settings = Settings(backend="openai", generator=ep, judge=ep, max_cost_usd=1.0, retries=0)
    captured = []

    def handler(request):
        body = json.loads(request.content)
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"text": "gemini-ok"})}}],
                "usage": {"prompt_tokens": 25, "completion_tokens": 10},
            },
        )

    runner = ModelRunner(settings, tmp_path, transport=httpx.MockTransport(handler))
    try:
        res = runner.structured("generator", "sys", "user", Answer)
        assert res.text == "gemini-ok"
        assert len(captured) == 1
        body = captured[0]
        assert "temperature" not in body
        assert "max_tokens" not in body
        assert body["maxOutputTokens"] == 512
        assert body["thinkingConfig"] == {"thinkingLevel": "low"}
    finally:
        runner.close()


def test_offline_estimator_without_tiktoken_and_image_reservation(monkeypatch):
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    ascii_body = {"messages": [{"role": "user", "content": "x-ray fracture left radius"}]}
    cjk_body = {"messages": [{"role": "user", "content": "左侧桡骨远端骨折伴骨皮质连续性中断"}]}
    ascii_est = estimate_text_tokens(ascii_body, "openai")
    cjk_est = estimate_text_tokens(cjk_body, "openai")
    assert ascii_est >= len(json.dumps(ascii_body, separators=(",", ":")).encode("utf-8"))
    assert cjk_est > len(json.dumps(cjk_body, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    ep = _endpoint(image_input_token_reservation=1105)
    assert estimate_request_tokens(ascii_body, 2, ep) == ascii_est + 2 * 1105


def test_model_runner_sqlite_wal_backend_and_cache_hits(monkeypatch, tmp_path):
    monkeypatch.setenv("FDL_TEST_KEY", "synthetic-key")
    ep = _endpoint(
        ledger_backend="sqlite-wal-v1",
        cached_input_usd_per_million=0.2,
    )
    settings = Settings(backend="openai", generator=ep, judge=ep, max_cost_usd=1.0, retries=0)
    calls = 0

    def handler(_):
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"text": "wal"})}}],
                "usage": {
                    "prompt_tokens": 2000,
                    "completion_tokens": 100,
                    "prompt_tokens_details": {"cached_tokens": 1500},
                },
            },
        )

    runner = ModelRunner(settings, tmp_path, transport=httpx.MockTransport(handler))
    try:
        assert runner.structured("generator", "sys", "user", Answer).text == "wal"
        assert runner.structured("generator", "sys", "user", Answer).text == "wal"
        assert calls == 1
        stats = runner.stats
        assert stats["backend"] == "sqlite-wal-v1"
        assert stats["cache_hits"] == 1
        assert stats["cost_usd"] == pytest.approx(0.004300, abs=1e-12)
        assert (tmp_path / "model_ledger.db").exists()
        assert not (tmp_path / "model_ledger.json").exists()
    finally:
        runner.close()


def test_batch_public_transport_mode_refuses_implicit_sync(monkeypatch, tmp_path):
    monkeypatch.setenv("FDL_TEST_KEY", "synthetic-key")
    ep = _endpoint(transport_mode="batch_public")
    settings = Settings(backend="openai", generator=ep, judge=ep, max_cost_usd=1.0, retries=0)
    runner = ModelRunner(settings, tmp_path, transport=httpx.MockTransport(lambda _: pytest.fail("must not call")))
    try:
        with pytest.raises(ConfigurationError, match="public-unrestricted"):
            runner.structured("generator", "sys", "user", Answer)
    finally:
        runner.close()


def test_sqlite_ledger_over_reservation_blocks_subsequent_calls(monkeypatch, tmp_path):
    monkeypatch.setenv("FDL_TEST_KEY", "synthetic-key")
    ep = _endpoint(ledger_backend="sqlite-wal-v1", max_input_tokens=2000, max_output_tokens=128)
    settings = Settings(backend="openai", generator=ep, judge=ep, max_cost_usd=1.0, retries=0)

    def handler(_):
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"text": "ok"})}}],
                "usage": {"prompt_tokens": 2100, "completion_tokens": 10},
            },
        )

    runner = ModelRunner(settings, tmp_path, transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(BudgetExceeded, match="exceeded"):
            runner.structured("generator", "sys", "user", Answer)
        with pytest.raises(BudgetExceeded, match="prior"):
            runner.structured("generator", "sys", "other", Answer)
    finally:
        runner.close()
