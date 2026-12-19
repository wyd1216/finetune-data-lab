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
        active = 0
        peak = 0
        first_wave_arrived = 0
        full_wave_event = asyncio.Event()

        async def handler(_request):
            nonlocal active, peak, first_wave_arrived
            active += 1
            peak = max(peak, active)
            try:
                if first_wave_arrived < concurrency:
                    first_wave_arrived += 1
                    if first_wave_arrived >= concurrency:
                        full_wave_event.set()
                    # Synchronize the opening wave so slow sync SQLite fsync commits on shared
                    # runners cannot expire the 50ms sleep before the semaphore fills.
                    await asyncio.wait_for(full_wave_event.wait(), timeout=5.0)
                await asyncio.sleep(0.05)
            finally:
                active -= 1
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
            return elapsed, peak, active, results, summary, chain
        finally:
            ledger.close()

    t1, peak_c1, active_c1, r1, s1, c1 = asyncio.run(run_case(1, 100_000, 16))
    t4, peak_c4, active_c4, r4, s4, c4 = asyncio.run(run_case(4, 100_000, 16))
    t8, peak_c8, active_c8, r8, s8, c8 = asyncio.run(run_case(8, 100_000, 16))
    assert all(r["error"] is None and r["status_code"] == 200 for r in r1 + r4 + r8)
    assert active_c1 == 0 and active_c4 == 0 and active_c8 == 0
    # Deterministic semaphore concurrency invariants (avoids flaky c=8 vs c=4 wall-clock fsync jitter).
    assert peak_c1 == 1, f"Expected peak_c1 == 1, got {peak_c1}"
    assert peak_c4 == 4, f"Expected peak_c4 == 4, got {peak_c4}"
    assert peak_c8 == 8, f"Expected peak_c8 == 8, got {peak_c8}"
    assert peak_c8 > peak_c4 and peak_c8 <= 8
    assert t4 < t1 * 0.7, f"Expected c=4 speedup vs c=1: c1={t1:.3f}s c4={t4:.3f}s"
    assert c1["valid"] and c4["valid"] and c8["valid"]
    assert s1["total_tokens"] == s4["total_tokens"] == s8["total_tokens"] == 16 * 600

    # Strict budget cap: 20 items x 600 tokens, limit = 6000 => exactly 10 admitted, 10 blocked, 0 overshoot!
    _, peak_cap, active_cap, r_cap, s_cap, c_cap = asyncio.run(run_case(8, 6_000, 20))
    ok = sum(1 for r in r_cap if r["error"] is None)
    blocked = sum(1 for r in r_cap if isinstance(r["error"], BudgetExceeded))
    other = sum(1 for r in r_cap if r["error"] is not None and not isinstance(r["error"], BudgetExceeded))
    assert active_cap == 0
    assert peak_cap == 8, f"Expected peak_cap == 8, got {peak_cap}"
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
        # 429 releases call & funds; ambiguous 503 retains full reservation conservatively; 200 reconciles.
        summary = ledger.summary()
        r0 = ledger.get_reservation("r-retry:a0")
        r1 = ledger.get_reservation("r-retry:a1")
        r2 = ledger.get_reservation("r-retry:a2")
        assert r0["status"] == "released" and r0["effective_call"] == 0 and r0["effective_cost_usd"] == 0.0
        assert r1["status"] == "reserved" and r1["effective_call"] == 1 and r1["effective_input_tokens"] == 1000
        assert r2["status"] == "reconciled" and r2["effective_input_tokens"] == 100
        assert summary["calls"] == 2
        assert summary["conservative_pending"] == 1
        assert summary["total_tokens"] == 1320
        assert ledger.verify_chain()["valid"] is True
    finally:
        ledger.close()


@pytest.mark.parametrize("status_code", [500, 502, 504])
def test_async_transport_retains_reservation_on_ambiguous_5xx(tmp_path, status_code):
    ep = _endpoint(max_concurrency=1, max_input_tokens=400, max_output_tokens=128)
    with SQLiteLedger(tmp_path / f"s{status_code}.db", max_total_tokens=10_000, max_cost_usd=10.0) as ledger:
        async def handler(_request):
            return httpx.Response(status_code, text="upstream error")

        async def run():
            async with AsyncPooledTransport(
                ep, ledger, transport=httpx.MockTransport(handler), max_retries=0, api_key="k"
            ) as pool:
                return await pool.post_json("generator", {}, request_hash="h", request_id="req")

        resp = asyncio.run(run())
        assert resp.status_code == status_code
        row = ledger.get_reservation("req:a0")
        assert row["status"] == "reserved"
        assert row["effective_call"] == 1
        assert row["effective_input_tokens"] == 400
        assert row["effective_output_tokens"] == 128
        assert ledger.summary()["conservative_pending"] == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"base_backoff_s": -1.0},
        {"base_backoff_s": float("nan")},
        {"base_backoff_s": True},
        {"max_backoff_s": -0.1},
        {"max_backoff_s": float("inf")},
        {"max_retry_after_s": -1.0},
        {"max_retry_after_s": float("nan")},
        {"max_retry_after_s": float("inf")},
    ],
)
def test_async_transport_rejects_invalid_backoff_parameters(tmp_path, kwargs):
    ep = _endpoint()
    with SQLiteLedger(tmp_path / "bo.db", max_cost_usd=1.0) as ledger:
        with pytest.raises(ValueError):
            AsyncPooledTransport(ep, ledger, api_key="k", **kwargs)


def test_async_transport_reserves_worst_case_cached_or_cache_write_rate(tmp_path):
    called = False

    async def handler(_request):
        nonlocal called
        called = True
        return httpx.Response(200, json={"choices": [], "usage": {"input_tokens": 0, "output_tokens": 0}})

    # Cached input rate (50.0) exceeds base input rate (1.0): worst-case reservation = (1000*50 + 128*1)/1e6 = 0.050128.
    ep = _endpoint(
        provider_dialect="anthropic",
        input_usd_per_million=1.0,
        cached_input_usd_per_million=50.0,
        output_usd_per_million=1.0,
        max_input_tokens=1000,
        max_output_tokens=128,
    )
    with SQLiteLedger(tmp_path / "hot.db", max_cost_usd=0.001128) as ledger:
        async def run():
            async with AsyncPooledTransport(ep, ledger, transport=httpx.MockTransport(handler), api_key="k") as pool:
                return await pool.post_json("generator", {}, request_hash="h", request_id="r")

        with pytest.raises(BudgetExceeded, match="max_cost_usd"):
            asyncio.run(run())
        assert called is False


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
    calls = 0

    async def handler(request):
        nonlocal calls
        calls += 1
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
        assert calls == 6
        assert runner.stats["calls"] == 6
        assert runner.stats["total_tokens"] == 360

        # Re-running the same items hits self.cache with zero extra remote calls.
        cached_results = asyncio.run(runner.structured_batch_async(items, transport=httpx.MockTransport(handler)))
        assert [r["result"].text for r in cached_results] == [f"echo:item-{i}" for i in range(6)]
        assert calls == 6
        assert runner.stats["cache_hits"] == 6
    finally:
        runner.close()


def test_structured_batch_async_preflight_gates_and_input_bounds(monkeypatch, tmp_path):
    from finetune_data_lab.ai import ModelError

    sent = []

    async def handler(request):
        sent.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"text": "ok"})}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    item = {"role": "generator", "system": "sys", "user": "short", "schema": SimpleAnswer}

    # 1. Non-openai backend refused upfront.
    monkeypatch.setenv("FDL_TEST_KEY", "synthetic-key")
    ep_ok = _endpoint(max_input_tokens=1000, max_output_tokens=128)
    r_backend = ModelRunner(Settings(backend="data_designer", generator=ep_ok, max_cost_usd=1.0), tmp_path / "b")
    try:
        with pytest.raises(ConfigurationError, match="backend='openai'"):
            asyncio.run(r_backend.structured_batch_async([item], transport=httpx.MockTransport(handler)))
    finally:
        r_backend.close()

    # 2. transport_mode='batch_public' refused upfront.
    ep_batch = _endpoint(transport_mode="batch_public", max_input_tokens=1000, max_output_tokens=128)
    r_batch = ModelRunner(Settings(backend="openai", generator=ep_batch, max_cost_usd=1.0), tmp_path / "bp")
    try:
        with pytest.raises(ConfigurationError, match="public-unrestricted"):
            asyncio.run(r_batch.structured_batch_async([item], transport=httpx.MockTransport(handler)))
    finally:
        r_batch.close()

    # 3. max_cost_usd=None refused upfront as ConfigurationError.
    r_nocost = ModelRunner(Settings(backend="openai", generator=ep_ok, max_cost_usd=None), tmp_path / "nc")
    try:
        with pytest.raises(ConfigurationError, match="max_cost_usd"):
            asyncio.run(r_nocost.structured_batch_async([item], transport=httpx.MockTransport(handler)))
    finally:
        r_nocost.close()

    # 4. Missing API key refused upfront as ConfigurationError when uncached items exist.
    monkeypatch.delenv("FDL_TEST_KEY", raising=False)
    r_nokey = ModelRunner(Settings(backend="openai", generator=ep_ok, max_cost_usd=1.0), tmp_path / "nk")
    try:
        with pytest.raises(ConfigurationError, match="FDL_TEST_KEY"):
            asyncio.run(r_nokey.structured_batch_async([item], transport=httpx.MockTransport(handler)))
    finally:
        r_nokey.close()

    # 5. Oversized prompt rejected pre-flight with ModelError without sending while valid sibling succeeds.
    monkeypatch.setenv("FDL_TEST_KEY", "synthetic-key")
    ep_small = _endpoint(max_input_tokens=1024, max_output_tokens=128)
    r_bound = ModelRunner(Settings(backend="openai", generator=ep_small, max_cost_usd=1.0), tmp_path / "ob")
    try:
        oversized = {"role": "generator", "system": "sys", "user": "x" * 2000, "schema": SimpleAnswer}
        res = asyncio.run(r_bound.structured_batch_async([oversized, item], transport=httpx.MockTransport(handler)))
        assert len(sent) == 1
        assert isinstance(res[0]["error"], ModelError)
        assert res[0]["result"] is None
        assert res[1]["error"] is None
        assert res[1]["result"].text == "ok"
    finally:
        r_bound.close()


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


@pytest.mark.parametrize(
    "bad_prefix",
    ["", ".", "..", "../escaped", "sub/file", "sub\\file", "bad\x00name", "a..b", "has space"],
)
def test_write_openai_batch_shards_rejects_path_traversal_prefix(tmp_path, bad_prefix):
    out_dir = tmp_path / "shards"
    items = [{"custom_id": "c1", "body": {}}]
    with pytest.raises(ValueError, match="Invalid shard prefix"):
        write_openai_batch_shards(
            items,
            out_dir,
            data_scope=PUBLIC_UNRESTRICTED_SCOPE,
            prefix=bad_prefix,
        )
    assert not list(tmp_path.glob("escaped*"))
    assert not out_dir.exists()


def test_write_openai_batch_shards_atomic_replace_cleanup_and_symlink_guard(monkeypatch, tmp_path):
    import os
    from finetune_data_lab import batch_api

    out_dir = tmp_path / "shards"
    items = [{"custom_id": "c1", "body": {"v": 1}}]
    replaced = []
    real_replace = os.replace

    def spy_replace(src, dst):
        replaced.append((str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(batch_api.os, "replace", spy_replace)
    paths = write_openai_batch_shards(items, out_dir, data_scope=PUBLIC_UNRESTRICTED_SCOPE, prefix="safe-v1.0")
    assert len(paths) == 1
    assert len(replaced) == 1
    assert replaced[0][0] != replaced[0][1]
    assert not list(out_dir.glob("*.tmp"))

    # Simulate os.replace failure: temporary file must be cleaned up.
    def boom_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(batch_api.os, "replace", boom_replace)
    with pytest.raises(OSError, match="disk full"):
        write_openai_batch_shards(items, out_dir, data_scope=PUBLIC_UNRESTRICTED_SCOPE, prefix="fail_clean")
    assert not list(out_dir.glob("*.tmp"))

    # Pre-existing symlink target escaping output_dir must be rejected.
    outside = tmp_path / "outside.jsonl"
    outside.write_text("do-not-overwrite", encoding="utf-8")
    escape_link = out_dir / "linked_0000.jsonl"
    escape_link.symlink_to(outside)
    monkeypatch.setattr(batch_api.os, "replace", real_replace)
    with pytest.raises(ValueError, match="escapes output_dir"):
        write_openai_batch_shards(items, out_dir, data_scope=PUBLIC_UNRESTRICTED_SCOPE, prefix="linked")
    assert outside.read_text(encoding="utf-8") == "do-not-overwrite"


def test_openai_batch_shards_enforce_50k_request_cap():
    from finetune_data_lab.batch_api import MAX_OPENAI_BATCH_REQUESTS

    items = [{"custom_id": str(i)} for i in range(MAX_OPENAI_BATCH_REQUESTS + 1)]
    shards = shard_openai_batch_jsonl(items, data_scope=PUBLIC_UNRESTRICTED_SCOPE)
    assert len(shards) == 2
    assert len(shards[0].splitlines()) == MAX_OPENAI_BATCH_REQUESTS
    assert len(shards[1].splitlines()) == 1

    for bad_cap in (0, -1, MAX_OPENAI_BATCH_REQUESTS + 1, True):
        with pytest.raises(ValueError, match="max_shard_requests"):
            shard_openai_batch_jsonl(
                items[:1],
                data_scope=PUBLIC_UNRESTRICTED_SCOPE,
                max_shard_requests=bad_cap,
            )
