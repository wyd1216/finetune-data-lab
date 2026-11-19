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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from PIL import Image
from pydantic import BaseModel, ValidationError

from .models import ImageRef, ModelEndpoint, Settings
from .inference import InferenceRole, endpoint_role

logger = logging.getLogger(__name__)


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
        inp, out = endpoint.max_input_tokens, endpoint.max_output_tokens
        cost = (inp * endpoint.input_usd_per_million + out * endpoint.output_usd_per_million) / 1_000_000
        with self.locked() as data:
            totals = self.totals(data)
            if data["accounting_violation"]:
                raise BudgetExceeded("A prior provider usage report exceeded its configured reservation")
            if totals["calls"] >= self.settings.max_model_calls:
                raise BudgetExceeded("max_model_calls reached")
            if totals["total_tokens"] + inp + out > self.settings.max_total_tokens:
                raise BudgetExceeded("max_total_tokens cannot accommodate the next request reservation")
            if totals["cost_usd"] + cost > self.settings.max_cost_usd + 1e-12:
                raise BudgetExceeded("max_cost_usd cannot accommodate the next request reservation")
            attempt = len(data["attempts"])
            data["attempts"].append({
                "role": role, "request_hash": request_hash, "status": "reserved",
                "input_tokens": inp, "output_tokens": out, "cost_usd": cost,
            })
            _write_json(self.path, data)
            return attempt

    def reconcile(self, attempt: int, endpoint: ModelEndpoint, usage: Any) -> None:
        # Missing/invalid usage (including transport failure) retains the complete
        # reservation. No optimistic refund is made for HTTP errors or timeouts.
        if not isinstance(usage, dict):
            return
        inp, out = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if any(type(x) is not int or x < 0 for x in (inp, out)):
            return
        with self.locked() as data:
            entry = data["attempts"][attempt]
            over = inp > entry["input_tokens"] or out > entry["output_tokens"]
            entry.update(input_tokens=inp, output_tokens=out,
                         cost_usd=(inp * endpoint.input_usd_per_million + out * endpoint.output_usd_per_million) / 1_000_000,
                         status="reported")
            if over:
                data["accounting_violation"] = True
            _write_json(self.path, data)
            if over:
                raise BudgetExceeded("Provider usage exceeded its configured token reservation; further requests blocked")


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
                    status, payload = response.status_code, response.json()
                    if status >= 400:
                        payload = {"error": {"message": f"Upstream provider returned HTTP {status}",
                                             "type": "provider_error"}}
                except Exception as exc:
                    gateway.error = exc
                    # Non-retryable status stops the SDK; the original typed error
                    # is raised outside its exception/logging machinery.
                    status = 400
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
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        return self

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


class ModelRunner:
    def __init__(self, settings: Settings, root: Path, *, transport: httpx.BaseTransport | None = None):
        self.settings, self.root = settings, Path(root)
        self.cache = self.root / "model_cache"
        self.ledger = _Ledger(settings, self.root)
        self.client = httpx.Client(transport=transport, follow_redirects=False, trust_env=False)
        self._cache_hits = 0

    @property
    def stats(self) -> dict:
        with self.ledger.locked() as data:
            return {**self.ledger.totals(data), "cache_hits": self._cache_hits}

    def close(self) -> None:
        self.client.close()

    def _endpoint(self, role: str) -> ModelEndpoint:
        try:
            family = endpoint_role(role)
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from None
        endpoint = getattr(self.settings, family)
        if endpoint is None:
            raise ConfigurationError(f"Configure the {role} endpoint")
        if not all(math.isfinite(x) for x in (endpoint.input_usd_per_million, endpoint.output_usd_per_million)):
            raise ConfigurationError("Endpoint token prices must be finite")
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

    def _send(self, role: str, endpoint: ModelEndpoint, body: dict, request_hash: str) -> httpx.Response:
        if self.settings.max_cost_usd is None:
            raise ConfigurationError("Set a positive max_cost_usd before paid inference")
        key = os.environ.get(endpoint.api_key_env)
        if not key:
            raise ConfigurationError(f"Set API key environment variable {endpoint.api_key_env}")
        if body.get("model") != endpoint.model or body.get("stream"):
            raise ModelError("Unexpected provider model or streaming request")
        # Bound the endpoint request, including SDK-generated schema instructions.
        body["max_tokens"] = min(body.get("max_tokens", endpoint.max_output_tokens), endpoint.max_output_tokens)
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
        text_bound = len(_canonical(text_body).encode()) + 1024
        if text_bound + image_count * endpoint.image_input_token_reservation > endpoint.max_input_tokens:
            raise ModelError("Prompt exceeds configured conservative max_input_tokens reservation")
        attempt = self.ledger.reserve(role, endpoint, request_hash)
        try:
            response = self.client.post(endpoint.base_url.rstrip("/") + "/chat/completions", json=body,
                                        headers={"Authorization": f"Bearer {key}"}, timeout=endpoint.timeout_seconds)
        except httpx.HTTPError as exc:
            raise ModelError(f"Provider transport failed ({type(exc).__name__}); full reservation retained") from None
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        self.ledger.reconcile(attempt, endpoint, payload.get("usage") if isinstance(payload, dict) else None)
        return response

    @staticmethod
    def _parse(value: Any, schema: type[BaseModel]) -> BaseModel:
        if isinstance(value, BaseModel):
            value = value.model_dump()
        if isinstance(value, str):
            value = json.loads(value)
        # strict=True prevents e.g. a judge's "false" string becoming a pass.
        return schema.model_validate(value, strict=True)

    def structured(self, role: InferenceRole, system: str, user: str,
                   schema: type[BaseModel], images: list[ImageRef] | None = None) -> BaseModel:
        endpoint = self._endpoint(role)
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

    def _openai(self, role, endpoint, system, user, schema, image_urls, request_hash):
        content = [{"type": "text", "text": user}]
        content.extend({"type": "image_url", "image_url": {"url": x}} for x in image_urls)
        body = {"model": endpoint.model, "temperature": 0, "max_tokens": endpoint.max_output_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
                "response_format": {"type": "json_schema", "json_schema": {"name": schema.__name__,
                                    "strict": True, "schema": schema.model_json_schema()}}}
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
