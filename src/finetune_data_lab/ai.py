"""Metered structured inference, with a real NVIDIA Data Designer adapter.

Data Designer is deliberately pointed at a private loopback gateway. Admission
and charging happen at the HTTP boundary, including SDK retries, rather than
around a potentially multi-request SDK call. Only the gateway sees real keys.
"""
from __future__ import annotations

import base64
import contextlib
import fcntl
import hashlib
import io
import json
import logging
import math
import os
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal, Sequence
from urllib.parse import urlsplit

import httpx
from PIL import Image
from pydantic import BaseModel, ValidationError

from .ledger_sqlite import LedgerBudgetError, SQLiteLedger, cost_tolerance
from .models import ImageRef, ModelEndpoint, Settings
from .inference import InferenceRole, endpoint_role

logger = logging.getLogger(__name__)

_DIALECT_FRAMING_TOKENS = {
    "openai": (256, 16),
    "anthropic": (384, 24),
    "gemini": (256, 16),
}


class ConfigurationError(ValueError):
    """Inference is not configured sufficiently to make a request."""


class BudgetExceeded(RuntimeError):
    """A persisted run limit prevents another provider request."""


class ModelError(RuntimeError):
    """A provider did not return valid, usable structured output."""


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _hash(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with temp.open("x", encoding="utf-8") as stream:
            os.chmod(temp, 0o600)
            stream.write(_canonical(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _strict_nonneg_int(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _validate_endpoint_pricing(endpoint: ModelEndpoint) -> None:
    for name in ("input_usd_per_million", "output_usd_per_million", "batch_discount"):
        val = getattr(endpoint, name)
        if not math.isfinite(val):
            raise ConfigurationError(f"Endpoint {name} must be finite")
    for name in ("cached_input_usd_per_million", "cache_write_usd_per_million"):
        val = getattr(endpoint, name)
        if val is not None and not math.isfinite(val):
            raise ConfigurationError(f"Endpoint {name} must be finite")


def max_input_usd_per_million(endpoint: ModelEndpoint) -> float:
    """Worst-case per-million input token USD rate for conservative reservation."""
    cache_write_rate = 0.0
    if endpoint.provider_dialect == "anthropic":
        cache_write_rate = (
            endpoint.cache_write_usd_per_million
            if endpoint.cache_write_usd_per_million is not None
            else 1.25 * endpoint.input_usd_per_million
        )
    return max(
        endpoint.input_usd_per_million,
        endpoint.cached_input_usd_per_million or 0.0,
        cache_write_rate,
    )


def reconcile_provider_usage(usage: Any, endpoint: ModelEndpoint) -> dict[str, Any]:
    """Compute exact provider-dialect token counts and USD cost from reported usage.

    Raises ``ValueError`` for malformed, negative, bool, or inconsistent counts
    (including ``cached_tokens > prompt_tokens`` or dialect mismatches) so callers
    never apply silent fallbacks or optimistic refunds.
    """
    if not isinstance(usage, dict):
        raise ValueError("Usage payload must be a dict")
    _validate_endpoint_pricing(endpoint)

    has_openai = (
        "prompt_tokens" in usage
        or "completion_tokens" in usage
        or "prompt_tokens_details" in usage
    )
    has_anthropic = (
        "input_tokens" in usage
        or "output_tokens" in usage
        or "cache_creation_input_tokens" in usage
        or "cache_read_input_tokens" in usage
    )
    if has_openai and has_anthropic:
        raise ValueError("Ambiguous usage payload mixes OpenAI and Anthropic token fields")

    if endpoint.provider_dialect == "anthropic":
        if has_openai:
            raise ValueError("Anthropic endpoint received OpenAI prompt_tokens usage format")
        inp = _strict_nonneg_int(usage.get("input_tokens"), "input_tokens")
        out = _strict_nonneg_int(usage.get("output_tokens"), "output_tokens")
        cache_write = (
            _strict_nonneg_int(usage["cache_creation_input_tokens"], "cache_creation_input_tokens")
            if "cache_creation_input_tokens" in usage
            else 0
        )
        cache_read = (
            _strict_nonneg_int(usage["cache_read_input_tokens"], "cache_read_input_tokens")
            if "cache_read_input_tokens" in usage
            else 0
        )
        write_rate = (
            endpoint.cache_write_usd_per_million
            if endpoint.cache_write_usd_per_million is not None
            else 1.25 * endpoint.input_usd_per_million
        )
        read_rate = (
            endpoint.cached_input_usd_per_million
            if endpoint.cached_input_usd_per_million is not None
            else endpoint.input_usd_per_million
        )
        cost_usd = (
            (
                inp * endpoint.input_usd_per_million
                + cache_write * write_rate
                + cache_read * read_rate
                + out * endpoint.output_usd_per_million
            )
            / 1_000_000
            * endpoint.batch_discount
        )
        return {
            "reconciled": True,
            "dialect": "anthropic",
            "input_tokens": inp + cache_write + cache_read,
            "uncached_input_tokens": inp,
            "cached_input_tokens": cache_read,
            "cache_write_tokens": cache_write,
            "output_tokens": out,
            "cost_usd": cost_usd,
        }

    if has_anthropic:
        raise ValueError(
            f"{endpoint.provider_dialect} endpoint received Anthropic token usage format"
        )
    inp = _strict_nonneg_int(usage.get("prompt_tokens"), "prompt_tokens")
    out = _strict_nonneg_int(usage.get("completion_tokens"), "completion_tokens")
    details = usage.get("prompt_tokens_details")
    if details is None:
        cached = 0
    elif not isinstance(details, dict):
        raise ValueError("prompt_tokens_details must be a dict")
    elif "cached_tokens" in details:
        cached = _strict_nonneg_int(details["cached_tokens"], "cached_tokens")
    else:
        cached = 0
    if cached > inp:
        raise ValueError("cached_tokens cannot exceed prompt_tokens")
    uncached = inp - cached
    cached_rate = (
        endpoint.cached_input_usd_per_million
        if endpoint.cached_input_usd_per_million is not None
        else endpoint.input_usd_per_million
    )
    cost_usd = (
        (
            uncached * endpoint.input_usd_per_million
            + cached * cached_rate
            + out * endpoint.output_usd_per_million
        )
        / 1_000_000
        * endpoint.batch_discount
    )
    return {
        "reconciled": True,
        "dialect": endpoint.provider_dialect,
        "input_tokens": inp,
        "uncached_input_tokens": uncached,
        "cached_input_tokens": cached,
        "cache_write_tokens": 0,
        "output_tokens": out,
        "cost_usd": cost_usd,
    }


def estimate_text_tokens(text_body: dict[str, Any], dialect: str = "openai") -> int:
    """Conservative offline UTF-8/CJK token upper bound; never downloads tokenizers.

    Byte-level BPE tokenizers emit at most 1 token per UTF-8 byte; adding a 25%
    margin on multibyte (CJK/Unicode) bytes plus dialect framing overhead keeps
    reservations >= actual usage without any network call.
    """
    raw = _canonical(text_body)
    utf8_bytes = len(raw.encode("utf-8"))
    non_ascii_bytes = sum(len(ch.encode("utf-8")) for ch in raw if ord(ch) > 127)
    base_overhead, per_message = _DIALECT_FRAMING_TOKENS.get(dialect, (256, 16))
    messages = text_body.get("messages", [])
    msg_count = len(messages) if isinstance(messages, list) else 0
    return utf8_bytes + math.ceil(non_ascii_bytes * 0.25) + base_overhead + per_message * msg_count


def estimate_request_tokens(text_body: dict[str, Any], image_count: int, endpoint: ModelEndpoint) -> int:
    """Conservative offline input-token reservation including configured image tokens."""
    if type(image_count) is not int or image_count < 0:
        raise ValueError("image_count must be a non-negative integer")
    return estimate_text_tokens(text_body, endpoint.provider_dialect) + (
        image_count * endpoint.image_input_token_reservation
    )


class _Ledger:
    def __init__(self, settings: Settings, root: Path):
        self.settings = settings
        self.path = root / "model_ledger.json"
        self.lock_path = root / "model_ledger.lock"
        root.mkdir(parents=True, exist_ok=True)

    @contextlib.contextmanager
    def locked(self):
        with self.lock_path.open("a") as lock:
            os.chmod(self.lock_path, 0o600)
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                if self.path.exists():
                    try:
                        data = json.loads(self.path.read_text())
                        if data.get("version") != 1 or not isinstance(data.get("attempts"), list):
                            raise ValueError
                    except (ValueError, OSError) as exc:
                        raise ConfigurationError("Model ledger is unreadable; refusing to reset accounting") from exc
                else:
                    data = {"version": 1, "attempts": [], "accounting_violation": False}
                yield data
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def totals(data: dict) -> dict:
        attempts = data["attempts"]
        inp = sum(x["input_tokens"] for x in attempts)
        out = sum(x["output_tokens"] for x in attempts)
        return {
            "calls": len(attempts), "model_calls": len(attempts),
            "input_tokens": inp, "output_tokens": out, "total_tokens": inp + out,
            "cost_usd": sum(x["cost_usd"] for x in attempts),
            "conservative_pending": sum(x["status"] != "reported" for x in attempts),
        }

    def reserve(self, role: str, endpoint: ModelEndpoint, request_hash: str) -> int:
        if self.settings.max_cost_usd is None:
            raise ConfigurationError("Set a positive max_cost_usd before paid inference")
        _validate_endpoint_pricing(endpoint)
        inp, out = endpoint.max_input_tokens, endpoint.max_output_tokens
        cost = (
            (inp * max_input_usd_per_million(endpoint) + out * endpoint.output_usd_per_million)
            / 1_000_000
            * endpoint.batch_discount
        )
        with self.locked() as data:
            totals = self.totals(data)
            if data["accounting_violation"]:
                raise BudgetExceeded("A prior provider usage report exceeded its configured reservation")
            if totals["calls"] >= self.settings.max_model_calls:
                raise BudgetExceeded("max_model_calls reached")
            if totals["total_tokens"] + inp + out > self.settings.max_total_tokens:
                raise BudgetExceeded("max_total_tokens cannot accommodate the next request reservation")
            if totals["cost_usd"] + cost > self.settings.max_cost_usd + cost_tolerance(self.settings.max_cost_usd):
                raise BudgetExceeded("max_cost_usd cannot accommodate the next request reservation")
            attempt = len(data["attempts"])
            data["attempts"].append({
                "role": role, "request_hash": request_hash, "status": "reserved",
                "input_tokens": inp, "output_tokens": out, "cost_usd": cost,
                "reconciled": False,
            })
            _write_json(self.path, data)
            return attempt

    def reconcile(self, attempt: int, endpoint: ModelEndpoint, usage: Any) -> dict[str, Any] | None:
        # Missing/invalid usage (including transport failure) retains the complete
        # reservation. No optimistic refund is made for HTTP errors or timeouts.
        if not isinstance(usage, dict):
            return None
        try:
            reconciled = reconcile_provider_usage(usage, endpoint)
        except ValueError as exc:
            logger.warning("Ignoring invalid provider usage payload (%s); reservation retained", exc)
            return None
        inp, out = reconciled["input_tokens"], reconciled["output_tokens"]
        actual_cost = reconciled["cost_usd"]
        with self.locked() as data:
            entry = data["attempts"][attempt]
            reserved_cost = float(entry["cost_usd"])
            over = (
                inp > entry["input_tokens"]
                or out > entry["output_tokens"]
                or actual_cost > reserved_cost + cost_tolerance(reserved_cost)
            )
            entry.update(
                input_tokens=inp,
                output_tokens=out,
                cached_input_tokens=reconciled["cached_input_tokens"],
                cache_write_tokens=reconciled["cache_write_tokens"],
                cost_usd=actual_cost,
                status="reported",
                reconciled=True,
                provider_dialect=reconciled["dialect"],
            )
            if over:
                data["accounting_violation"] = True
            _write_json(self.path, data)
            if over:
                raise BudgetExceeded("Provider usage exceeded its configured token/cost reservation; further requests blocked")
        return reconciled


class _Gateway:
    """Only supported SDK route is allowed; unknown routes cannot call a model."""
    def __init__(self, runner: ModelRunner, role: str, endpoint: ModelEndpoint, request_hash: str):
        self.runner, self.role, self.endpoint = runner, role, endpoint
        self.request_hash = request_hash
        self.attempts = 0
        self.error: Exception | None = None
        self.lock = threading.Lock()

    def __enter__(self):
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass  # Never log SDK headers, model responses or credentials.

            def do_POST(self):
                status, payload = 400, {"error": {"message": "Unsupported inference request", "type": "invalid_request_error"}}
                try:
                    if self.path != "/v1/chat/completions":
                        raise ModelError("Data Designer requested an unsupported API route")
                    length = int(self.headers.get("Content-Length", "0"))
                    if length <= 0 or length > 100_000_000:
                        raise ModelError("Invalid inference request length")
                    body = json.loads(self.rfile.read(length))
                    with gateway.lock:
                        if gateway.attempts >= gateway.runner.settings.retries + 1:
                            raise ModelError("Logical inference retry limit reached")
                        gateway.attempts += 1
                        response = gateway.runner._send(gateway.role, gateway.endpoint, body, gateway.request_hash)
                    status = response.status_code
                    try:
                        payload = response.json()
                    except ValueError:
                        if status >= 400:
                            payload = {"error": {"message": f"Upstream provider returned HTTP {status} (non-JSON body)",
                                                 "type": "provider_error"}}
                        else:
                            raise ModelError(f"Upstream provider returned non-JSON response (HTTP {status})") from None
                    else:
                        if status >= 400:
                            payload = {"error": {"message": f"Upstream provider returned HTTP {status}",
                                                 "type": "provider_error"}}
                except Exception as exc:
                    gateway.error = exc
                    # Non-retryable status stops the SDK; the original typed error
                    # is raised outside its exception/logging machinery.
                    status = 400
                    payload = {"error": {"message": f"{type(exc).__name__}", "type": "gateway_error"}}
                encoded = _canonical(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                try:
                    self.wfile.write(encoded)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        return self

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


class ModelRunner:
    def __init__(
        self,
        settings: Settings,
        root: Path,
        *,
        transport: httpx.BaseTransport | None = None,
        sqlite_ledger: SQLiteLedger | None = None,
    ):
        self.settings, self.root = settings, Path(root)
        self.cache = self.root / "model_cache"
        self.ledger = _Ledger(settings, self.root)
        self._sqlite_ledger: SQLiteLedger | None = sqlite_ledger
        self._owned_sqlite_ledger = False
        if self._sqlite_ledger is None:
            endpoints = (settings.generator, settings.judge)
            if any(ep is not None and ep.ledger_backend == "sqlite-wal-v1" for ep in endpoints):
                self._sqlite_ledger = SQLiteLedger(
                    self.root / "model_ledger.db",
                    max_model_calls=settings.max_model_calls,
                    max_total_tokens=settings.max_total_tokens,
                    max_cost_usd=settings.max_cost_usd,
                )
                self._owned_sqlite_ledger = True
        self.client = httpx.Client(transport=transport, follow_redirects=False, trust_env=False)
        self._cache_hits = 0

    @property
    def stats(self) -> dict:
        if self._sqlite_ledger is not None:
            return self._sqlite_ledger.summary()
        with self.ledger.locked() as data:
            return {**self.ledger.totals(data), "cache_hits": self._cache_hits}

    def close(self) -> None:
        self.client.close()
        if self._owned_sqlite_ledger and self._sqlite_ledger is not None:
            self._sqlite_ledger.close()

    def _endpoint(self, role: str) -> ModelEndpoint:
        try:
            family = endpoint_role(role)
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from None
        endpoint = getattr(self.settings, family)
        if endpoint is None:
            raise ConfigurationError(f"Configure the {role} endpoint")
        _validate_endpoint_pricing(endpoint)
        parsed = urlsplit(endpoint.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ConfigurationError("Endpoint must be an HTTP(S) base URL without embedded credentials or query strings")
        return endpoint

    @staticmethod
    def _images(images: list[ImageRef]) -> list[str]:
        encoded = []
        for image in images:
            path = Path(image.path)
            try:
                content = path.read_bytes()
                if hashlib.sha256(content).hexdigest() != image.sha256:
                    raise ModelError("Image content does not match its recorded hash")
                with Image.open(io.BytesIO(content)) as im:
                    fmt = im.format
                    if fmt not in ("PNG", "JPEG"):
                        raise ModelError("Only PNG/JPEG inference images are supported")
                    im.verify()
            except (OSError, ValueError) as exc:
                raise ModelError("Inference image is missing or unreadable") from exc
            mime = "image/png" if fmt == "PNG" else "image/jpeg"
            encoded.append(f"data:{mime};base64,{base64.b64encode(content).decode()}")
        return encoded

    def _reserve_ledger(self, role: str, endpoint: ModelEndpoint, request_hash: str) -> int | str:
        if self._sqlite_ledger is not None:
            inp, out = endpoint.max_input_tokens, endpoint.max_output_tokens
            cost = (
                (inp * max_input_usd_per_million(endpoint) + out * endpoint.output_usd_per_million)
                / 1_000_000
                * endpoint.batch_discount
            )
            req_id = f"{request_hash}:{uuid.uuid4().hex}"
            try:
                return self._sqlite_ledger.reserve(
                    role=role,
                    request_hash=request_hash,
                    request_id=req_id,
                    reserved_input_tokens=inp,
                    reserved_output_tokens=out,
                    reserved_cost_usd=cost,
                    provider_dialect=endpoint.provider_dialect,
                )
            except LedgerBudgetError as exc:
                raise BudgetExceeded(str(exc)) from None
            except ValueError as exc:
                raise ConfigurationError(str(exc)) from None
        return self.ledger.reserve(role, endpoint, request_hash)

    def _reconcile_ledger(self, attempt: int | str, endpoint: ModelEndpoint, usage: Any) -> dict[str, Any] | None:
        if self._sqlite_ledger is not None:
            if not isinstance(usage, dict):
                return None
            try:
                reconciled = reconcile_provider_usage(usage, endpoint)
            except ValueError as exc:
                logger.warning("Ignoring invalid provider usage payload (%s); reservation retained", exc)
                return None
            try:
                self._sqlite_ledger.reconcile(
                    str(attempt),
                    actual_input_tokens=reconciled["input_tokens"],
                    actual_output_tokens=reconciled["output_tokens"],
                    actual_cost_usd=reconciled["cost_usd"],
                    cached_input_tokens=reconciled["cached_input_tokens"],
                    cache_write_tokens=reconciled["cache_write_tokens"],
                    usage=usage,
                    usage_known=True,
                    provider_dialect=reconciled["dialect"],
                )
            except LedgerBudgetError as exc:
                raise BudgetExceeded(str(exc)) from None
            return reconciled
        return self.ledger.reconcile(int(attempt), endpoint, usage)

    @staticmethod
    def _estimate_bounded_input_tokens(body: dict[str, Any], endpoint: ModelEndpoint) -> int:
        text_body = json.loads(_canonical(body))
        image_count = 0
        for message in text_body.get("messages", []):
            if isinstance(message.get("content"), list):
                for part in message["content"]:
                    if part.get("type") == "image_url":
                        url = part.get("image_url", {}).get("url", "")
                        if not url.startswith(("data:image/png;base64,", "data:image/jpeg;base64,")):
                            raise ModelError("Inference images must be validated local PNG/JPEG data URLs")
                        part["image_url"] = {"url": "<image>"}
                        image_count += 1
        return estimate_request_tokens(text_body, image_count, endpoint)

    def _send(self, role: str, endpoint: ModelEndpoint, body: dict, request_hash: str) -> httpx.Response:
        if self.settings.max_cost_usd is None:
            raise ConfigurationError("Set a positive max_cost_usd before paid inference")
        key = os.environ.get(endpoint.api_key_env)
        if not key:
            raise ConfigurationError(f"Set API key environment variable {endpoint.api_key_env}")
        if body.get("model") != endpoint.model or body.get("stream"):
            raise ModelError("Unexpected provider model or streaming request")
        # Bound the endpoint request, including SDK-generated schema instructions.
        if endpoint.provider_dialect == "gemini":
            body["maxOutputTokens"] = min(
                body.get("maxOutputTokens", endpoint.max_output_tokens),
                endpoint.max_output_tokens,
            )
            body.pop("temperature", None)
            body.pop("max_tokens", None)
        else:
            body["max_tokens"] = min(body.get("max_tokens", endpoint.max_output_tokens), endpoint.max_output_tokens)
        if self._estimate_bounded_input_tokens(body, endpoint) > endpoint.max_input_tokens:
            raise ModelError("Prompt exceeds configured conservative max_input_tokens reservation")
        attempt = self._reserve_ledger(role, endpoint, request_hash)
        try:
            response = self.client.post(endpoint.base_url.rstrip("/") + "/chat/completions", json=body,
                                        headers={"Authorization": f"Bearer {key}"}, timeout=endpoint.timeout_seconds)
        except httpx.HTTPError as exc:
            raise ModelError(f"Provider transport failed ({type(exc).__name__}); full reservation retained") from None
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        self._reconcile_ledger(attempt, endpoint, payload.get("usage") if isinstance(payload, dict) else None)
        return response

    @staticmethod
    def _parse(value: Any, schema: type[BaseModel]) -> BaseModel:
        if isinstance(value, BaseModel):
            value = value.model_dump()
        if isinstance(value, str):
            value = json.loads(value)
        # strict=True prevents e.g. a judge's "false" string becoming a pass.
        return schema.model_validate(value, strict=True)

    @staticmethod
    def _build_chat_body(
        endpoint: ModelEndpoint,
        system: str,
        user: str,
        schema: type[BaseModel],
        image_urls: list[str],
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": user}]
        content.extend({"type": "image_url", "image_url": {"url": x}} for x in image_urls)
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "strict": True,
                "schema": schema.model_json_schema(),
            },
        }
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        if endpoint.provider_dialect == "gemini":
            return {
                "model": endpoint.model,
                "maxOutputTokens": endpoint.max_output_tokens,
                "thinkingConfig": {"thinkingLevel": "low"},
                "messages": messages,
                "response_format": response_format,
            }
        return {
            "model": endpoint.model,
            "temperature": 0,
            "max_tokens": endpoint.max_output_tokens,
            "messages": messages,
            "response_format": response_format,
        }

    def structured(self, role: InferenceRole, system: str, user: str,
                   schema: type[BaseModel], images: list[ImageRef] | None = None) -> BaseModel:
        endpoint = self._endpoint(role)
        if endpoint.transport_mode == "batch_public":
            raise ConfigurationError(
                "transport_mode='batch_public' requires calling batch_api explicitly with data_scope='public-unrestricted'"
            )
        if self.settings.backend not in ("data_designer", "openai"):
            raise ConfigurationError("ModelRunner supports only data_designer/openai; use the configured runner factory")
        image_urls = self._images(images or [])
        fingerprint = {"version": 1, "settings": self.settings.model_dump(mode="json"),
                       "role": role, "system": system, "user": user,
                       "schema": schema.model_json_schema(), "images": [x.sha256 for x in images or []]}
        request_hash = _hash(fingerprint)
        cache_file = self.cache / f"{request_hash}.json"
        if cache_file.exists():
            try:
                result = self._parse(json.loads(cache_file.read_text()), schema)
            except (ValueError, ValidationError):
                cache_file.unlink(missing_ok=True)
            else:
                self._cache_hits += 1
                if self._sqlite_ledger is not None:
                    self._sqlite_ledger.increment_cache_hit(request_hash=request_hash)
                return result
        if self.settings.max_cost_usd is None:
            raise ConfigurationError("Set a positive max_cost_usd before paid inference")
        if not os.environ.get(endpoint.api_key_env):
            raise ConfigurationError(f"Set API key environment variable {endpoint.api_key_env}")
        if self.settings.backend == "data_designer":
            result = self._designer(role, endpoint, system, user, schema, image_urls, request_hash)
        else:
            result = self._openai(role, endpoint, system, user, schema, image_urls, request_hash)
        _write_json(cache_file, result.model_dump(mode="json"))
        return result

    async def structured_batch_async(
        self,
        items: Sequence[dict[str, Any]],
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> list[dict[str, Any]]:
        """Execute multiple structured requests via AsyncPooledTransport (requires SQLiteLedger)."""
        from .async_transport import AsyncPooledTransport

        if self._sqlite_ledger is None:
            raise ConfigurationError(
                "transport_mode='async_pool' requires a transactional SQLiteLedger "
                "(set ledger_backend='sqlite-wal-v1' or pass sqlite_ledger=...)"
            )
        if self.settings.backend != "openai":
            raise ConfigurationError(
                "structured_batch_async supports only backend='openai'; use structured() for other backends"
            )
        if not items:
            return []
        endpoint = self._endpoint(items[0]["role"])
        if endpoint.transport_mode == "batch_public":
            raise ConfigurationError(
                "transport_mode='batch_public' requires calling batch_api explicitly with data_scope='public-unrestricted'"
            )
        if self.settings.max_cost_usd is None:
            raise ConfigurationError("Set a positive max_cost_usd before paid inference")

        results_by_index: dict[int, dict[str, Any]] = {}
        to_send: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            role = item["role"]
            ep = self._endpoint(role)
            if ep != endpoint:
                raise ConfigurationError("structured_batch_async items must share a single endpoint configuration")
            schema = item["schema"]
            imgs = self._images(item.get("images") or [])
            fp = {
                "version": 1,
                "settings": self.settings.model_dump(mode="json"),
                "role": role,
                "system": item["system"],
                "user": item["user"],
                "schema": schema.model_json_schema(),
                "images": [x.sha256 for x in item.get("images") or []],
            }
            req_hash = _hash(fp)
            cache_file = self.cache / f"{req_hash}.json"
            if cache_file.exists():
                try:
                    cached_result = self._parse(json.loads(cache_file.read_text()), schema)
                except (ValueError, ValidationError):
                    cache_file.unlink(missing_ok=True)
                else:
                    self._cache_hits += 1
                    self._sqlite_ledger.increment_cache_hit(request_hash=req_hash)
                    results_by_index[idx] = {"index": idx, "result": cached_result, "error": None}
                    continue
            body = self._build_chat_body(ep, item["system"], item["user"], schema, imgs)
            try:
                est_tokens = self._estimate_bounded_input_tokens(body, ep)
            except ModelError as exc:
                results_by_index[idx] = {"index": idx, "result": None, "error": exc}
                continue
            if est_tokens > ep.max_input_tokens:
                results_by_index[idx] = {
                    "index": idx,
                    "result": None,
                    "error": ModelError("Prompt exceeds configured conservative max_input_tokens reservation"),
                }
                continue
            to_send.append({
                "index": idx,
                "role": role,
                "body": body,
                "request_hash": req_hash,
                "schema": schema,
                "cache_file": cache_file,
            })

        if to_send:
            if not os.environ.get(endpoint.api_key_env):
                raise ConfigurationError(f"Set API key environment variable {endpoint.api_key_env}")
            async with AsyncPooledTransport(
                endpoint,
                self._sqlite_ledger,
                max_concurrency=endpoint.max_concurrency,
                transport=transport,
                max_retries=self.settings.retries,
            ) as pool:
                raw_results = await pool.post_many(to_send)

            for spec, res in zip(to_send, raw_results, strict=True):
                orig_idx = spec["index"]
                if res["error"] is not None:
                    results_by_index[orig_idx] = {"index": orig_idx, "result": None, "error": res["error"]}
                    continue
                resp = res["response"]
                if resp.status_code >= 400:
                    results_by_index[orig_idx] = {
                        "index": orig_idx,
                        "result": None,
                        "error": ModelError(f"Provider request failed (HTTP {resp.status_code})"),
                    }
                    continue
                try:
                    payload = resp.json()
                    parsed = self._parse(payload["choices"][0]["message"]["content"], spec["schema"])
                except (ValueError, KeyError, IndexError, TypeError, ValidationError) as exc:
                    results_by_index[orig_idx] = {"index": orig_idx, "result": None, "error": ModelError(type(exc).__name__)}
                else:
                    _write_json(spec["cache_file"], parsed.model_dump(mode="json"))
                    results_by_index[orig_idx] = {"index": orig_idx, "result": parsed, "error": None}
        return [results_by_index[i] for i in range(len(items))]

    def _openai(self, role, endpoint, system, user, schema, image_urls, request_hash):
        body = self._build_chat_body(endpoint, system, user, schema, image_urls)
        for attempt in range(self.settings.retries + 1):
            try:
                response = self._send(role, endpoint, body, request_hash)
                if response.status_code >= 400:
                    if response.status_code not in (408, 429) and response.status_code < 500:
                        raise ConfigurationError(f"Provider rejected request (HTTP {response.status_code})")
                    raise ModelError(f"Provider request failed (HTTP {response.status_code})")
                payload = response.json()
                value = payload["choices"][0]["message"]["content"]
                return self._parse(value, schema)
            except (ValueError, KeyError, IndexError, TypeError, ModelError) as exc:
                if isinstance(exc, ConfigurationError):
                    raise
                logger.warning("Structured inference attempt %s failed (%s)", attempt + 1, type(exc).__name__)
        raise ModelError("Provider exhausted structured inference attempts; no valid result cached")

    def _designer(self, role, endpoint, system, user, schema, image_urls, request_hash):
        try:
            import pandas as pd
            import data_designer.config as dd
            from data_designer.interface import DataDesigner
        except ImportError as exc:
            raise ConfigurationError("Install finetune-data-lab[engines] for the data_designer backend") from exc
        # Seed values prevent untrusted braces in evidence from becoming Jinja
        # expressions. SDK providers never receive real credentials.
        with _Gateway(self, role, endpoint, request_hash) as gateway:
            provider = dd.ModelProvider(name="metered", endpoint=gateway.url,
                                        api_key="local-accounting-gateway", provider_type="openai")
            model = dd.ModelConfig(alias="task", model=endpoint.model, provider="metered", skip_health_check=True,
                                   inference_parameters=dd.ChatCompletionInferenceParams(
                                       temperature=0, max_tokens=endpoint.max_output_tokens,
                                       timeout=endpoint.timeout_seconds + 5, max_parallel_requests=1))
            builder = dd.DataDesignerConfigBuilder(model_configs=[model])
            seed = {"task_system": system, "task_user": user}
            if image_urls:
                seed["task_images"] = image_urls
            builder.with_seed_dataset(dd.DataFrameSeedSource(df=pd.DataFrame([seed])))
            contexts = [dd.ImageContext(column_name="task_images")] if image_urls else None
            builder.add_column(dd.LLMStructuredColumnConfig(
                name="result", model_alias="task", prompt="{{ task_user }}",
                system_prompt="{{ task_system }}", output_format=schema,
                multi_modal_context=contexts))
            designer = DataDesigner(model_providers=[provider], artifact_path=self.root / "designer",
                                    auto_configure_logging=False)
            designer.set_run_config(dd.RunConfig(max_conversation_restarts=self.settings.retries,
                                                max_conversation_correction_steps=0,
                                                max_in_flight_tasks=1, buffer_size=1))
            try:
                # Preview runs the real structured column engine in memory. It
                # avoids persisting provider configurations or image seed rows.
                preview = designer.preview(builder, num_records=1)
                if gateway.error:
                    raise gateway.error
                if preview.dataset is None or len(preview.dataset) != 1:
                    raise ModelError("Data Designer returned no valid structured record")
                return self._parse(preview.dataset.iloc[0]["result"], schema)
            except (BudgetExceeded, ConfigurationError):
                raise
            except Exception:
                if gateway.error:
                    raise gateway.error from None
                raise ModelError("Data Designer failed to produce a valid structured record") from None
