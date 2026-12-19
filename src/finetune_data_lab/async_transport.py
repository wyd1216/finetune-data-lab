"""Bounded asynchronous HTTP transport backed by a transactional SQLiteLedger.

Reuses core httpx>=0.28,<1 with explicit Semaphore concurrency caps and
Retry-After / exponential backoff + jitter on 429 and transient 5xx responses.
Refuses to run against unlocked JSON ledgers.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
import os
import random
from typing import Any, Awaitable, Callable, Sequence
from urllib.parse import urlsplit
import uuid

import httpx

from .ledger_sqlite import LedgerBudgetError, SQLiteLedger
from .models import ModelEndpoint

_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})


def parse_retry_after(value: str | None, *, max_delay: float = 30.0) -> float | None:
    """Parse numeric seconds or HTTP-date Retry-After header, bounded to max_delay."""
    if value is None or not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        try:
            dt = parsedate_to_datetime(text)
        except (TypeError, ValueError, OverflowError):
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        if not math.isfinite(delta):
            return None
        return max(0.0, min(delta, max_delay))
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return min(seconds, max_delay)


def _validate_endpoint_url(endpoint: ModelEndpoint) -> None:
    parsed = urlsplit(endpoint.base_url)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "Endpoint must be an HTTP(S) base URL without embedded credentials or query strings"
        )
    for field_name in (
        "input_usd_per_million",
        "output_usd_per_million",
        "batch_discount",
    ):
        value = getattr(endpoint, field_name)
        if not math.isfinite(value):
            raise ValueError(f"Endpoint {field_name} must be finite")
    for opt_name in ("cached_input_usd_per_million", "cache_write_usd_per_million"):
        value = getattr(endpoint, opt_name)
        if value is not None and not math.isfinite(value):
            raise ValueError(f"Endpoint {opt_name} must be finite")


def _max_reservation_cost_usd(endpoint: ModelEndpoint) -> float:
    from .ai import max_input_usd_per_million

    return (
        (
            endpoint.max_input_tokens * max_input_usd_per_million(endpoint)
            + endpoint.max_output_tokens * endpoint.output_usd_per_million
        )
        / 1_000_000
        * endpoint.batch_discount
    )


class AsyncPooledTransport:
    """Bounded async HTTP pool enforcing atomic SQLiteLedger budget reservations."""

    def __init__(
        self,
        endpoint: ModelEndpoint,
        ledger: SQLiteLedger,
        *,
        max_concurrency: int | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        max_retries: int = 2,
        base_backoff_s: float = 0.05,
        max_backoff_s: float = 5.0,
        max_retry_after_s: float = 30.0,
        api_key: str | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
    ):
        if not isinstance(ledger, SQLiteLedger):
            raise TypeError(
                "AsyncPooledTransport requires a transactional SQLiteLedger; "
                "concurrent requests are forbidden on unlocked JSON ledgers"
            )
        _validate_endpoint_url(endpoint)
        concurrency = endpoint.max_concurrency if max_concurrency is None else max_concurrency
        if type(concurrency) is not int or not 1 <= concurrency <= 64:
            raise ValueError("max_concurrency must be an integer between 1 and 64")
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        for label, value in (
            ("base_backoff_s", base_backoff_s),
            ("max_backoff_s", max_backoff_s),
            ("max_retry_after_s", max_retry_after_s),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{label} must be a non-negative finite number")

        self.endpoint = endpoint
        self.ledger = ledger
        self.max_concurrency = concurrency
        self.max_retries = max_retries
        self.base_backoff_s = float(base_backoff_s)
        self.max_backoff_s = float(max_backoff_s)
        self.max_retry_after_s = float(max_retry_after_s)
        self._api_key = api_key
        self._sleep = sleep_fn
        self._rng = rng or random.Random()
        self._semaphore = asyncio.Semaphore(concurrency)
        limits = httpx.Limits(
            max_connections=concurrency,
            max_keepalive_connections=concurrency,
        )
        self._client = httpx.AsyncClient(
            transport=transport,
            follow_redirects=False,
            trust_env=False,
            limits=limits,
            timeout=endpoint.timeout_seconds,
        )

    async def __aenter__(self) -> "AsyncPooledTransport":
        return self

    async def __aexit__(self, *_) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    def _backoff_delay(self, attempt: int, retry_after_header: str | None) -> float:
        parsed = parse_retry_after(retry_after_header, max_delay=self.max_retry_after_s)
        if parsed is not None:
            return parsed
        cap = min(self.max_backoff_s, self.base_backoff_s * (2 ** attempt))
        jitter = self._rng.uniform(0.0, cap * 0.25)
        return min(self.max_backoff_s, cap + jitter)

    def _auth_header(self) -> dict[str, str]:
        key = self._api_key if self._api_key is not None else os.environ.get(self.endpoint.api_key_env)
        if not key:
            raise ValueError(f"Set API key environment variable {self.endpoint.api_key_env}")
        return {"Authorization": f"Bearer {key}"}

    async def post_json(
        self,
        role: str,
        body: dict[str, Any],
        *,
        request_hash: str,
        request_id: str | None = None,
        path: str = "/chat/completions",
    ) -> httpx.Response:
        """Reserve atomically, send via bounded async pool, and reconcile/release."""
        from .ai import BudgetExceeded, reconcile_provider_usage

        headers = self._auth_header()
        url = self.endpoint.base_url.rstrip("/") + "/" + path.lstrip("/")
        base_id = request_id or uuid.uuid4().hex
        reserved_cost = _max_reservation_cost_usd(self.endpoint)
        response: httpx.Response | None = None

        async with self._semaphore:
            for attempt in range(self.max_retries + 1):
                attempt_id = f"{base_id}:a{attempt}"
                try:
                    self.ledger.reserve(
                        role=role,
                        request_hash=request_hash,
                        request_id=attempt_id,
                        reserved_input_tokens=self.endpoint.max_input_tokens,
                        reserved_output_tokens=self.endpoint.max_output_tokens,
                        reserved_cost_usd=reserved_cost,
                        provider_dialect=self.endpoint.provider_dialect,
                    )
                except LedgerBudgetError as exc:
                    raise BudgetExceeded(str(exc)) from None

                try:
                    response = await self._client.post(
                        url,
                        json=body,
                        headers=headers,
                        timeout=self.endpoint.timeout_seconds,
                    )
                except httpx.HTTPError as exc:
                    # Ambiguous network/timeout failure: retain full reservation conservatively.
                    self.ledger.record_event(
                        "async_transport_error",
                        {
                            "request_id": attempt_id,
                            "error_type": type(exc).__name__,
                            "reservation_retained": True,
                        },
                    )
                    raise

                status = response.status_code
                if 200 <= status < 300:
                    try:
                        payload = response.json()
                    except ValueError:
                        payload = None
                    usage = payload.get("usage") if isinstance(payload, dict) else None
                    if isinstance(usage, dict):
                        try:
                            rec = reconcile_provider_usage(usage, self.endpoint)
                        except ValueError:
                            rec = None
                        if rec is not None:
                            try:
                                self.ledger.reconcile(
                                    attempt_id,
                                    actual_input_tokens=rec["input_tokens"],
                                    actual_output_tokens=rec["output_tokens"],
                                    actual_cost_usd=rec["cost_usd"],
                                    cached_input_tokens=rec["cached_input_tokens"],
                                    cache_write_tokens=rec["cache_write_tokens"],
                                    usage=usage,
                                    usage_known=True,
                                    provider_dialect=rec["dialect"],
                                )
                            except LedgerBudgetError as exc:
                                raise BudgetExceeded(str(exc)) from None
                    return response

                if status in _RETRYABLE_STATUSES:
                    if status == 429:
                        # Confirmed pre-execution rate-limit rejection: release call and funds.
                        self.ledger.release(
                            attempt_id,
                            reason=f"http_{status}",
                            release_call=True,
                        )
                    else:
                        # Ambiguous 5xx failure (500/502/503/504) may have been billed upstream;
                        # retain the full reservation conservatively.
                        self.ledger.record_event(
                            "async_retryable_server_error",
                            {
                                "request_id": attempt_id,
                                "status_code": status,
                                "reservation_retained": True,
                            },
                        )
                    if attempt < self.max_retries:
                        delay = self._backoff_delay(attempt, response.headers.get("Retry-After"))
                        await self._sleep(delay)
                        continue
                    return response

                # Non-retryable 4xx rejection: release funds while keeping the event audited.
                self.ledger.release(
                    attempt_id,
                    reason=f"http_{status}",
                    release_call=False,
                )
                return response

        assert response is not None
        return response

    async def post_many(
        self,
        items: Sequence[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Execute a batch of JSON POST specs concurrently under semaphore + WAL budget."""
        async def _run(index: int, item: dict[str, Any]) -> dict[str, Any]:
            try:
                resp = await self.post_json(
                    item["role"],
                    item["body"],
                    request_hash=item["request_hash"],
                    request_id=item.get("request_id"),
                    path=item.get("path", "/chat/completions"),
                )
                return {"index": index, "status_code": resp.status_code, "response": resp, "error": None}
            except Exception as exc:
                return {"index": index, "status_code": None, "response": None, "error": exc}

        return await asyncio.gather(*(_run(i, item) for i, item in enumerate(items)))
