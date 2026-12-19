"""Public-unrestricted Batch API adapters (OpenAI byte-sharded, Gemini idempotent, Anthropic gated).

Restricted/clinical/DUA corpora MUST NOT be routed to non-ZDR Batch APIs; every
entry point requires explicit ``data_scope="public-unrestricted"``.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Callable, Sequence

from .ledger_sqlite import SQLiteLedger, jcs_digest

PUBLIC_UNRESTRICTED_SCOPE = "public-unrestricted"
MAX_OPENAI_BATCH_BYTES = 200_000_000
DEFAULT_OPENAI_SHARD_BYTES = 150_000_000
_ANTHROPIC_CUSTOM_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def require_public_unrestricted_scope(data_scope: str) -> None:
    """Enforce that non-ZDR Batch APIs only receive public-unrestricted data."""
    if data_scope != PUBLIC_UNRESTRICTED_SCOPE:
        raise PermissionError(
            f"Batch API requires data_scope={PUBLIC_UNRESTRICTED_SCOPE!r}; "
            f"refusing {data_scope!r} to protect restricted/DUA/clinical data from non-ZDR batch endpoints"
        )


def shard_openai_batch_jsonl(
    requests: Sequence[dict[str, Any]],
    *,
    data_scope: str,
    max_shard_bytes: int = DEFAULT_OPENAI_SHARD_BYTES,
) -> list[bytes]:
    """Shard OpenAI Batch JSONL strictly by encoded UTF-8 byte cap (<=200 MB).

    Protects against inline base64 dual-image expansion exceeding the 200 MB
    file limit well before hitting the 50,000 request-count cap.
    """
    require_public_unrestricted_scope(data_scope)
    if type(max_shard_bytes) is not int or max_shard_bytes <= 0 or max_shard_bytes > MAX_OPENAI_BATCH_BYTES:
        raise ValueError(
            f"max_shard_bytes must be an integer between 1 and {MAX_OPENAI_BATCH_BYTES}"
        )
    if not requests:
        return []

    seen_ids: set[str] = set()
    shards: list[bytes] = []
    current_parts: list[bytes] = []
    current_size = 0

    for item in requests:
        if not isinstance(item, dict):
            raise TypeError("Each OpenAI batch item must be a dict")
        custom_id = item.get("custom_id")
        if not isinstance(custom_id, str) or not custom_id.strip():
            raise ValueError("Each OpenAI batch item must include a non-empty custom_id")
        if custom_id in seen_ids:
            raise ValueError(f"Duplicate OpenAI batch custom_id: {custom_id!r}")
        seen_ids.add(custom_id)

        line = (
            json.dumps(item, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
            + b"\n"
        )
        line_len = len(line)
        if line_len > max_shard_bytes:
            raise ValueError(
                f"Single OpenAI batch item {custom_id!r} encodes to {line_len} bytes, "
                f"exceeding max_shard_bytes={max_shard_bytes}"
            )
        if current_parts and current_size + line_len > max_shard_bytes:
            shards.append(b"".join(current_parts))
            current_parts = [line]
            current_size = line_len
        else:
            current_parts.append(line)
            current_size += line_len

    if current_parts:
        shards.append(b"".join(current_parts))
    return shards


def write_openai_batch_shards(
    requests: Sequence[dict[str, Any]],
    output_dir: Path | str,
    *,
    data_scope: str,
    max_shard_bytes: int = DEFAULT_OPENAI_SHARD_BYTES,
    prefix: str = "openai_batch",
) -> list[Path]:
    """Write byte-capped OpenAI Batch JSONL shards atomically to output_dir."""
    shards = shard_openai_batch_jsonl(
        requests,
        data_scope=data_scope,
        max_shard_bytes=max_shard_bytes,
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for idx, payload in enumerate(shards):
        target = out / f"{prefix}_{idx:04d}.jsonl"
        target.write_bytes(payload)
        paths.append(target)
    return paths


def submit_gemini_batch_idempotent(
    ledger: SQLiteLedger,
    *,
    client_request_id: str,
    requests: Sequence[dict[str, Any]],
    data_scope: str,
    submit_fn: Callable[[Sequence[dict[str, Any]], str], dict[str, Any]],
) -> dict[str, Any]:
    """Persist client_request_id in SQLiteLedger before submitting Gemini batch.

    Retries with the same client_request_id and identical payload return the
    persisted record without re-invoking submit_fn, preventing double billing.
    """
    require_public_unrestricted_scope(data_scope)
    if not isinstance(ledger, SQLiteLedger):
        raise TypeError("submit_gemini_batch_idempotent requires a SQLiteLedger")
    if not isinstance(client_request_id, str) or not client_request_id.strip():
        raise ValueError("client_request_id must be a non-empty string")
    if not requests:
        raise ValueError("requests must be non-empty")

    payload_sha256 = jcs_digest(list(requests))
    created, record = ledger.register_batch_request(
        client_request_id,
        provider="gemini",
        data_scope=data_scope,
        payload_sha256=payload_sha256,
    )
    if not created:
        return {"idempotent_replay": True, **record}

    try:
        response = submit_fn(requests, client_request_id)
    except Exception as exc:
        ledger.complete_batch_request(
            client_request_id,
            status="failed",
            error_message=type(exc).__name__,
        )
        raise

    if not isinstance(response, dict):
        ledger.complete_batch_request(
            client_request_id,
            status="failed",
            error_message="invalid_submit_response",
        )
        raise ValueError("Gemini batch submit_fn must return a dict")

    batch_id = response.get("batch_id") or response.get("name")
    updated = ledger.complete_batch_request(
        client_request_id,
        status="submitted",
        provider_batch_id=str(batch_id) if batch_id is not None else None,
        response=response,
    )
    return {"idempotent_replay": False, **updated}


def build_anthropic_message_batch(
    requests: Sequence[dict[str, Any]],
    *,
    data_scope: str,
) -> dict[str, Any]:
    """Validate and construct an Anthropic Message Batches payload with non-ZDR gate."""
    require_public_unrestricted_scope(data_scope)
    if not requests:
        raise ValueError("Anthropic Message Batches payload must be non-empty")

    seen: set[str] = set()
    validated: list[dict[str, Any]] = []
    custom_ids: list[str] = []

    for item in requests:
        if not isinstance(item, dict):
            raise TypeError("Each Anthropic batch item must be a dict")
        custom_id = item.get("custom_id")
        if not isinstance(custom_id, str) or not _ANTHROPIC_CUSTOM_ID_RE.fullmatch(custom_id):
            raise ValueError(
                f"Invalid Anthropic custom_id {custom_id!r}: must match ^[A-Za-z0-9_-]{{1,64}}$"
            )
        if custom_id in seen:
            raise ValueError(f"Duplicate Anthropic batch custom_id: {custom_id!r}")
        params = item.get("params")
        if not isinstance(params, dict) or not {"model", "max_tokens", "messages"}.issubset(params):
            raise ValueError(
                f"Anthropic batch item {custom_id!r} params must include model, max_tokens, and messages"
            )
        seen.add(custom_id)
        custom_ids.append(custom_id)
        validated.append({"custom_id": custom_id, "params": params})

    return {
        "provider": "anthropic",
        "data_scope": data_scope,
        "requests": validated,
        "custom_ids": custom_ids,
    }
