"""Summarize completed QA runs without replaying requests or editing their journals."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

from finetune_data_lab.claim_quality import claim_types
from finetune_data_lab.evidence_gate import early_rejection
from finetune_data_lab.inference import endpoint_role
from finetune_data_lab.models import QA, Judgment
from finetune_data_lab.storage import read_json


def _events(path):
    # The recovery reader can truncate a torn tail. Diagnostics must be read-only.
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                raise ValueError("Incomplete event log. Resolve the interrupted run before profiling.")
            yield json.loads(line)


def _duration(event):
    value = event["elapsed_seconds"]
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid event duration")
    return value


def _seconds(values):
    return {key: round(value, 6) for key, value in values.items()}


def profile(roots):
    paths = [Path(root).resolve(strict=True) for root in roots]
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("Supply distinct completed runs")
    stages, coverage, roles, finished, statuses = (Counter() for _ in range(5))
    paired = vetoes = skipped = unfinished = eligible_runs = accepted = 0
    for root in paths:
        result = read_json(root / "result.json")
        invocation = read_json(root / "invocation.json")
        settings = invocation["settings"]
        if (result["status"] not in {"partial", "complete"} or type(result["accepted_count"]) is not int
                or result["accepted_count"] < 0):
            raise ValueError("Expected a finished QA run")
        statuses[result["status"]] += 1
        accepted += result["accepted_count"]
        seen = set()
        for event in _events(root / "pipeline_events.jsonl"):
            stage = event["stage"]
            if stage not in ("collection", "normalization_grouping", "record_processing", "delivery"):
                raise ValueError("Unknown pipeline stage")
            stages[stage] += _duration(event)
            seen.add(stage)
        coverage.update(seen)
        pending = {}
        journal = root / "inference_events.jsonl"
        recorded = result["model_usage"]["inference_stages"]
        events = _events(journal) if recorded or journal.exists() else ()
        requests = Counter()
        for index, event in enumerate(events):
            role = event["role"]
            endpoint_role(role)
            key = event["id"]
            if type(key) is not int:
                raise ValueError("Invalid inference request ID")
            if event["event"] == "started" and key == index:
                pending[key] = role
                requests[role] += 1
            elif event["event"] == "finished" and pending.pop(key, None) == role:
                roles[role] += _duration(event)
                finished[role] += 1
            else:
                raise ValueError("Inconsistent inference journal")
        if dict(requests) != {key: stats["requests"] for key, stats in recorded.items()}:
            raise ValueError("Inference journal disagrees with the run result")
        unfinished += len(pending)
        if settings.get("generation_policy", "legacy") != "legacy":
            continue  # A revision consumes both reviews.
        eligible_runs += 1
        contract = settings.get("qa_contract", "legacy")
        types = {"qa": QA, "judgment": Judgment} if contract == "legacy" else claim_types(contract)
        decisions = root / "decisions.jsonl"
        if not decisions.exists():
            continue
        for decision in _events(decisions):
            if decision["stage"] != "record_complete":
                continue
            for item in [*decision.get("checks", []), *decision["rejected"]]:
                if item.get("visual_review") == "not_requested":
                    skipped += 1
                if not {"visual_judgment", "evidence_judgment"} <= item.keys():
                    continue
                question = types["qa"].model_validate(item["qa"], strict=True)
                evidence = types["judgment"].model_validate(item["evidence_judgment"], strict=True)
                paired += 1
                if early_rejection(question, evidence):
                    if "sample_id" in item:
                        raise ValueError("Accepted QA contradicts its evidence assessment")
                    vetoes += 1
    return {"runs": len(paths), "run_statuses": dict(statuses), "accepted_rows": accepted,
            "pipeline_seconds": _seconds(stages), "runs_reporting_stage": dict(coverage),
            "inference_seconds_by_role": _seconds(roles), "finished_requests_by_role": dict(finished),
            "unfinished_requests": unfinished, "non_revision_runs": eligible_runs,
            "completed_pairs_with_both_reviews": paired, "conclusive_evidence_rejections_in_pairs": vetoes,
            "observed_visual_skips": skipped,
            "limitations": ["Stage and inference clocks overlap. Missing timings are unknown.",
                            "Veto counts describe observed decisions. They do not measure saved tokens or elapsed time."]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    try:
        print(json.dumps(profile(parser.parse_args().runs), indent=2, sort_keys=True, allow_nan=False))
    except (OSError, TypeError, ValueError, KeyError, RuntimeError, AttributeError):
        parser.error("Expected distinct completed QA run directories with consistent checkpoints and event logs.")
