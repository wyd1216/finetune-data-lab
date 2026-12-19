"""Tests for PR-3c AsyncPooledTransport and public-unrestricted Batch API adapters."""
from __future__ import annotations

import asyncio
import base64
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import json
import time

import httpx
import pytest
from pydantic import BaseModel

from finetune_data_lab.ai import BudgetExceeded, ConfigurationError, ModelRunner, _Ledger
from finetune_data_lab.async_transport import AsyncPooledTransport, parse_retry_after
from finetune_data_lab.batch_api import (
    MAX_OPENAI_BATCH_BYTES,
    PUBLIC_UNRESTRICTED_SCOPE,
    build_anthropic_message_batch,
    require_public_unrestricted_scope,
    shard_openai_batch_jsonl,
    submit_gemini_batch_idempotent,
    write_openai_batch_shards,
)
from finetune_data_lab.ledger_sqlite import SQLiteLedger
from finetune_data_lab.models import ModelEndpoint, Settings


class SimpleAnswer(BaseModel):
    text: str


def _endpoint(**overrides) -> ModelEndpoint:
    base = dict(
        base_url="https://provider.invalid/v1",
        model="synthetic-model",
        api_key_env="FDL_TEST_KEY",
        input_usd_per_million=2.0,
        output_usd_per_million=10.0,
        max_input_tokens=1000,
        max_output_tokens=200,
        max_concurrency=4,
        transport_mode="async_pool",
        ledger_backend="sqlite-wal-v1",
    )
    base.update(overrides)
    return ModelEndpoint(**base)


def test_async_transport_refuses_without_sqlite_ledger(monkeypatch, tmp_path):
    monkeypatch.setenv("FDL_TEST_KEY", "synthetic-key")
    ep = _endpoint()
    settings = Settings(backend="openai", generator=ep, judge=ep, max_cost_usd=1.0)
    json_ledger = _Ledger(settings, tmp_path)
    for bad in (None, json_ledger, {}, "not-a-ledger"):
        with pytest.raises(TypeError, match="SQLiteLedger"):
            AsyncPooledTransport(ep, bad)  # type: ignore[arg-type]

    # ModelRunner.structured_batch_async also refuses without SQLiteLedger.
    sync_ep = _endpoint(ledger_backend="json-v1", transport_mode="sync")
    sync_settings = Settings(backend="openai", generator=sync_ep, judge=sync_ep, max_cost_usd=1.0)
    runner = ModelRunner(sync_settings, tmp_path / "sync")
    try:
        with pytest.raises(ConfigurationError, match="SQLiteLedger"):
            asyncio.run(
                runner.structured_batch_async(
                    [{"role": "generator", "system": "s", "user": "u", "schema": SimpleAnswer}]
                )
            )
    finally:
        runner.close()


def test_async_pool_50ms_rtt_c4_c8_speedup_and_zero_overshoot(tmp_path):
    async def run_case(concurrency: int, max_tokens: int, n_items: int):
        async def handler(_request):
            await asyncio.sleep(0.05)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": json.dumps({"text": "ok"})}}],
                    "usage": {"prompt_tokens": 472, "completion_tokens": 128},
                },
            )

        ep = _endpoint(max_concurrency=concurrency, max_input_tokens=472, max_output_tokens=128)
        ledger = SQLiteLedger(tmp_path / f"c{concurrency}_{max_tokens}.db", max_total_tokens=max_tokens, max_cost_usd=100.0)
        items = [
            {"role": "generator", "body": {"model": ep.model}, "request_hash": f"h-{i}", "request_id": f"r-{i}"}
            for i in range(n_items)
        ]
        try:
            async with AsyncPooledTransport(
                ep,
                ledger,
                transport=httpx.MockTransport(handler),
                api_key="synthetic-key",
            ) as pool:
                t0 = time.monotonic()
                results = await pool.post_many(items)
                elapsed = time.monotonic() - t0
            summary = ledger.summary()
            chain = ledger.verify_chain()
            return elapsed, results, summary, chain
        finally:
            ledger.close()

    t1, r1, s1, c1 = asyncio.run(run_case(1, 100_000, 16))
    t4, r4, s4, c4 = asyncio.run(run_case(4, 100_000, 16))
    t8, r8, s8, c8 = asyncio.run(run_case(8, 100_000, 16))
    assert all(r["error"] is None and r["status_code"] == 200 for r in r1 + r4 + r8)
    assert t4 < t1 / 2.5, f"Expected c=4 speedup vs c=1: c1={t1:.3f}s c4={t4:.3f}s"
    assert t8 < t4 * 0.85, f"Expected c=8 speedup vs c=4: c4={t4:.3f}s c8={t8:.3f}s"
    assert c1["valid"] and c4["valid"] and c8["valid"]
    assert s8["total_tokens"] == 16 * 600

    # Strict budget cap: 20 items x 600 tokens, limit = 6000 => exactly 10 admitted, 10 blocked, 0 overshoot!
    _, r_cap, s_cap, c_cap = asyncio.run(run_case(8, 6_000, 20))
    ok = sum(1 for r in r_cap if r["error"] is None)
    blocked = sum(1 for r in r_cap if isinstance(r["error"], BudgetExceeded))
    other = sum(1 for r in r_cap if r["error"] is not None and not isinstance(r["error"], BudgetExceeded))
    assert ok == 10
    assert blocked == 10
    assert other == 0
    assert s_cap["total_tokens"] == 6_000
    assert c_cap["valid"] is True


def test_async_transport_429_retry_after_and_503_backoff(tmp_path):
    sleeps: list[float] = []
    attempts = 0
    future_http_date = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=2), usegmt=True)

    async def fake_sleep(delay: float):
        sleeps.append(delay)

    async def handler(_request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "1.5"}, text="rate limited")
        if attempts == 2:
            return httpx.Response(503, headers={"Retry-After": future_http_date}, text="unavailable")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"text": "recovered"})}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            },
        )

    assert parse_retry_after("1.5") == pytest.approx(1.5)
    assert parse_retry_after("999", max_delay=10.0) == pytest.approx(10.0)
    assert parse_retry_after("not-a-date") is None
    assert parse_retry_after("-5") is None

    ep = _endpoint(max_concurrency=2)
    ledger = SQLiteLedger(tmp_path / "retry.db", max_total_tokens=10_000, max_cost_usd=10.0)
    try:
        async def run():
            async with AsyncPooledTransport(
                ep,
                ledger,
                transport=httpx.MockTransport(handler),
                max_retries=2,
                sleep_fn=fake_sleep,
                api_key="synthetic-key",
            ) as pool:
                return await pool.post_json("generator", {"model": ep.model}, request_hash="h-retry", request_id="r-retry")

        resp = asyncio.run(run())
        assert resp.status_code == 200
        assert attempts == 3
        assert sleeps[0] == pytest.approx(1.5)
        assert 0.0 <= sleeps[1] <= 3.0
        # 2 retryable failures released; only 1 billed call remains.
        summary = ledger.summary()
        assert summary["calls"] == 1
        assert summary["total_tokens"] == 120
        assert ledger.verify_chain()["valid"] is True
    finally:
        ledger.close()


def test_async_transport_nonretryable_400_and_timeout_accounting(tmp_path):
    ep = _endpoint(max_concurrency=2, max_input_tokens=500, max_output_tokens=128)
    ledger = SQLiteLedger(tmp_path / "err.db", max_total_tokens=5_000, max_cost_usd=10.0)
    try:
        async def h_400(_request):
            return httpx.Response(400, json={"error": "bad request"})

        async def h_timeout(request):
            raise httpx.ReadTimeout("timeout", request=request)

        async def run():
            async with AsyncPooledTransport(ep, ledger, transport=httpx.MockTransport(h_400), api_key="k") as p1:
                r400 = await p1.post_json("generator", {}, request_hash="h1", request_id="req400")
                assert r400.status_code == 400
            async with AsyncPooledTransport(ep, ledger, transport=httpx.MockTransport(h_timeout), api_key="k") as p2:
                with pytest.raises(httpx.ReadTimeout):
                    await p2.post_json("generator", {}, request_hash="h2", request_id="reqto")

        asyncio.run(run())
        res_400 = ledger.get_reservation("req400:a0")
        res_to = ledger.get_reservation("reqto:a0")
        assert res_400["status"] == "released" and res_400["effective_cost_usd"] == 0.0 and res_400["effective_call"] == 1
        assert res_to["status"] == "reserved" and res_to["effective_input_tokens"] == 500
    finally:
        ledger.close()


def test_model_runner_structured_batch_async_end_to_end(monkeypatch, tmp_path):
    monkeypatch.setenv("FDL_TEST_KEY", "synthetic-key")
    ep = _endpoint(max_concurrency=4, max_input_tokens=1000, max_output_tokens=128)
    settings = Settings(backend="openai", generator=ep, judge=ep, max_cost_usd=5.0, retries=0)

    async def handler(request):
        body = json.loads(request.content)
        user_text = body["messages"][1]["content"][0]["text"]
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"text": f"echo:{user_text}"})}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            },
        )

    runner = ModelRunner(settings, tmp_path)
    try:
        items = [
            {"role": "generator", "system": "sys", "user": f"item-{i}", "schema": SimpleAnswer}
            for i in range(6)
        ]
        results = asyncio.run(runner.structured_batch_async(items, transport=httpx.MockTransport(handler)))
        assert [r["result"].text for r in results] == [f"echo:item-{i}" for i in range(6)]
        assert runner.stats["calls"] == 6
        assert runner.stats["total_tokens"] == 360
    finally:
        runner.close()


# --- Batch API Public-Unrestricted Gate & Adapters ---


@pytest.mark.parametrize("bad_scope", ["", "noncommercial-research", "restricted", "clinical", "physionet-dua"])
def test_batch_adapters_reject_non_public_unrestricted_scope(tmp_path, bad_scope):
    with pytest.raises(PermissionError, match="public-unrestricted"):
        require_public_unrestricted_scope(bad_scope)
    with pytest.raises(PermissionError):
        shard_openai_batch_jsonl([{"custom_id": "c1", "body": {}}], data_scope=bad_scope)
    with pytest.raises(PermissionError):
        build_anthropic_message_batch(
            [{"custom_id": "c1", "params": {"model": "m", "max_tokens": 64, "messages": []}}],
            data_scope=bad_scope,
        )
    ledger = SQLiteLedger(tmp_path / "gate.db")
    try:
        with pytest.raises(PermissionError):
            submit_gemini_batch_idempotent(
                ledger,
                client_request_id="g1",
                requests=[{"id": "1"}],
                data_scope=bad_scope,
                submit_fn=lambda r, cid: pytest.fail("must not call"),
            )
    finally:
        ledger.close()


def test_openai_byte_capped_sharding_dual_image_base64(tmp_path):
    # Synthetic dual-image inline base64 payloads (~200 KB each) sharded under a 500 KB cap.
    img_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"A" * 75_000).decode("ascii")
    items = [
        {
            "custom_id": f"case-{i}",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {"images": [img_b64, img_b64]},
        }
        for i in range(6)
    ]
    cap = 500_000
    shards = shard_openai_batch_jsonl(items, data_scope=PUBLIC_UNRESTRICTED_SCOPE, max_shard_bytes=cap)
    assert len(shards) == 3
    assert all(len(s) <= cap for s in shards)
    decoded_ids = [json.loads(line)["custom_id"] for s in shards for line in s.splitlines()]
    assert decoded_ids == [f"case-{i}" for i in range(6)]

    paths = write_openai_batch_shards(items, tmp_path / "shards", data_scope=PUBLIC_UNRESTRICTED_SCOPE, max_shard_bytes=cap)
    assert len(paths) == 3 and all(p.stat().st_size <= cap for p in paths)

    # Reject >200 MB cap explicitly.
    with pytest.raises(ValueError, match=str(MAX_OPENAI_BATCH_BYTES)):
        shard_openai_batch_jsonl(items, data_scope=PUBLIC_UNRESTRICTED_SCOPE, max_shard_bytes=MAX_OPENAI_BATCH_BYTES + 1)

    # Reject single oversized item explicitly.
    with pytest.raises(ValueError, match="Single OpenAI batch item"):
        shard_openai_batch_jsonl(items[:1], data_scope=PUBLIC_UNRESTRICTED_SCOPE, max_shard_bytes=1024)

    # Reject duplicate custom_id.
    with pytest.raises(ValueError, match="Duplicate"):
        shard_openai_batch_jsonl([items[0], items[0]], data_scope=PUBLIC_UNRESTRICTED_SCOPE, max_shard_bytes=cap)


def test_gemini_batch_idempotency_calls_submit_fn_once(tmp_path):
    ledger = SQLiteLedger(tmp_path / "gemini.db")
    calls = 0

    def submit_fn(reqs, cid):
        nonlocal calls
        calls += 1
        return {"batch_id": f"batches/{cid}", "count": len(reqs)}

    reqs = [{"custom_id": "g-1", "contents": [{"text": "synthetic"}]}]
    try:
        first = submit_gemini_batch_idempotent(
            ledger,
            client_request_id="job-001",
            requests=reqs,
            data_scope=PUBLIC_UNRESTRICTED_SCOPE,
            submit_fn=submit_fn,
        )
        second = submit_gemini_batch_idempotent(
            ledger,
            client_request_id="job-001",
            requests=reqs,
            data_scope=PUBLIC_UNRESTRICTED_SCOPE,
            submit_fn=submit_fn,
        )
        assert calls == 1
        assert first["idempotent_replay"] is False
        assert first["status"] == "submitted"
        assert second["idempotent_replay"] is True
        assert second["provider_batch_id"] == "batches/job-001"
        assert ledger.verify_chain()["valid"] is True

        # Reusing the same client_request_id with a different payload MUST fail.
        with pytest.raises(ValueError, match="different"):
            submit_gemini_batch_idempotent(
                ledger,
                client_request_id="job-001",
                requests=[{"custom_id": "g-2", "contents": []}],
                data_scope=PUBLIC_UNRESTRICTED_SCOPE,
                submit_fn=submit_fn,
            )
    finally:
        ledger.close()


def test_anthropic_batch_validates_unique_custom_ids():
    valid = build_anthropic_message_batch(
        [
            {"custom_id": "case_01-a", "params": {"model": "claude-test", "max_tokens": 64, "messages": []}},
            {"custom_id": "case_02-b", "params": {"model": "claude-test", "max_tokens": 64, "messages": []}},
        ],
        data_scope=PUBLIC_UNRESTRICTED_SCOPE,
    )
    assert valid["custom_ids"] == ["case_01-a", "case_02-b"]

    with pytest.raises(ValueError, match="Duplicate"):
        build_anthropic_message_batch(
            [
                {"custom_id": "dup_1", "params": {"model": "m", "max_tokens": 64, "messages": []}},
                {"custom_id": "dup_1", "params": {"model": "m", "max_tokens": 64, "messages": []}},
            ],
            data_scope=PUBLIC_UNRESTRICTED_SCOPE,
        )
    for bad_id in ("", "has space", "bad/id", "a" * 65):
        with pytest.raises(ValueError, match="Invalid Anthropic custom_id"):
            build_anthropic_message_batch(
                [{"custom_id": bad_id, "params": {"model": "m", "max_tokens": 64, "messages": []}}],
                data_scope=PUBLIC_UNRESTRICTED_SCOPE,
            )


def test_default_transport_mode_is_sync():
    ep = ModelEndpoint(
        base_url="https://provider.invalid/v1",
        model="m",
        input_usd_per_million=1.0,
        output_usd_per_million=2.0,
    )
    assert ep.transport_mode == "sync"
    assert ep.max_concurrency == 1
    assert ep.ledger_backend == "json-v1"
    assert "transport_mode" not in ep.model_dump(mode="json")
