"""Small provider-neutral inference contract and content-free stage accounting.

Role names describe the operation, not a promise of different underlying models.
Legacy generator/judge configuration remains the endpoint-selection contract.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from time import monotonic
from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel

from .models import ImageRef, Settings
from .storage import append_event, digest, read_events

InferenceRole = Literal["planner", "generator", "evidence_judge", "visual_judge", "judge", "cohort_extractor"]
ROLES = ("planner", "generator", "evidence_judge", "visual_judge")
Result = TypeVar("Result", bound=BaseModel)


def endpoint_role(role: str) -> Literal["generator", "judge"]:
    if role in ("planner", "generator", "cohort_extractor"):
        return "generator"
    if role in ("judge", "evidence_judge", "visual_judge"):
        return "judge"
    raise ValueError("Unknown model role")


class InferenceBackend(Protocol):
    @property
    def stats(self) -> dict: ...

    def structured(self, role: InferenceRole, system: str, user: str,
                   schema: type[Result], images: list[ImageRef] | None = None) -> Result: ...

    def close(self) -> None: ...


def public_model_provenance(settings: Settings, runner: InferenceBackend) -> dict:
    """Explicit allowlist: no API URLs, environment values, or full settings."""
    backend = runner.stats.get("backend", settings.backend)
    provenance = {}
    roles = (*ROLES, "cohort_extractor") if settings.cohort_policy != "off" else ROLES
    for role in roles:
        family = endpoint_role(role)
        if backend == "fixture":
            model, resolution, version = "fixed synthetic responses", "fixture", "fixture-1"
        elif backend == "codex":
            configured = getattr(settings, f"codex_{family}_model")
            model = configured or "Codex default (unresolved)"
            resolution = "configured" if configured else "cli_default_unresolved"
            version = runner.stats.get("cli_version", "unknown")
        else:
            endpoint = getattr(settings, family)
            model = endpoint.model if endpoint else "unconfigured"
            resolution, version = "configured" if endpoint else "unconfigured", "structured-2"
        provenance[role] = {"backend": backend, "model": model,
                            "model_resolution": resolution, "adapter_version": version}
    return provenance


class InstrumentedRunner:
    """Measure logical requests while underlying runners own durable billing.

    Timing excludes time spent between invocations. Process-kill gaps are exposed
    as unfinished requests; their tokens remain in the backend's durable ledger.
    """
    def __init__(self, runner: InferenceBackend, root: Path):
        self.runner = runner
        self.path = Path(root) / "inference_events.jsonl"
        self.events = read_events(self.path)

    def _append(self, event):
        append_event(self.path, event)
        self.events.append(event)

    @property
    def stats(self):
        stages = defaultdict(lambda: {"requests": 0, "unfinished_requests": 0,
            "completed_requests": 0, "failed_requests": 0, "limit_stops": 0,
            "model_calls": 0, "cache_hits": 0, "total_tokens": 0,
            "input_tokens": 0, "output_tokens": 0, "elapsed_seconds": 0.0})
        started, finished = {}, set()
        for event in self.events:
            stage = stages[event["role"]]
            if event["event"] == "started":
                stage["requests"] += 1
                started[event["id"]] = event["role"]
                continue
            finished.add(event["id"])
            stage["completed_requests" if event["status"] == "complete" else
                  "limit_stops" if event["status"] == "BudgetExceeded" else "failed_requests"] += 1
            for key in ("model_calls", "cache_hits", "total_tokens", "input_tokens", "output_tokens"):
                stage[key] += event.get(key, 0)
            stage["elapsed_seconds"] += event["elapsed_seconds"]
        for request_id, role in started.items():
            if request_id not in finished:
                stages[role]["unfinished_requests"] += 1
        return self.runner.stats | {"inference_stages": dict(stages),
            "stage_usage_semantics": "Backend ledger is authoritative; interrupted timing/accounting gaps are not estimated"}

    def structured(self, role, system, user, schema, images=None):
        endpoint_role(role)
        before = self.runner.stats
        request_id = len(self.events)
        request_hash = digest({"role": role, "system": system, "user": user,
                               "schema": schema.model_json_schema(),
                               "images": [image.sha256 for image in images or []]})
        self._append({"event": "started", "id": request_id, "role": role,
                      "request_sha256": request_hash})
        started = monotonic()
        status = "complete"
        try:
            return self.runner.structured(role, system, user, schema, images=images)
        except BaseException as exc:
            status = type(exc).__name__
            raise
        finally:
            after = self.runner.stats
            event = {"event": "finished", "id": request_id, "role": role,
                     "status": status, "elapsed_seconds": round(monotonic() - started, 6)}
            for key in ("model_calls", "cache_hits", "total_tokens", "input_tokens", "output_tokens"):
                event[key] = max(0, after.get(key, 0) - before.get(key, 0))
            self._append(event)

    def close(self):
        self.runner.close()
