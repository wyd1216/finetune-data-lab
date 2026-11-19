"""Bounded development study of source-evidence binding; never creates SFT.

Original responses are a before-state, not medical reference truth. The study
only calls the source-cohort role and keeps every original source immutable.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from .ai import BudgetExceeded
from .case_cohort import (BINDING_CASE_COHORT_VERSION, binding_issues,
                          build_cohort_receipt, cohort_extraction_input, cohort_prompt, cohort_schema)
from .cohort_pipeline import (assess_cohort, cohort_contract, prepare_cohort_records,
                              validate_cohort_source)
from .export import verify_export
from .inference import InstrumentedRunner, public_model_provenance
from .models import EvidenceRecord, Settings
from .storage import RunLock, digest, read_json, write_json

STUDY_VERSION = "source-binding-development-study-1"
DEVELOPMENT_SOURCE_IDS = ("PMC10164886", "PMC7781546", "PMC6226298", "PMC6359868", "PMC8493501")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _original_response(parent: Path, record, raw, metadata, parent_settings, watched):
    """Recover a failed original only if cache, request event and ledger agree."""
    receipt = record.metadata.get("case_cohort")
    if receipt is not None:
        return receipt["semantic_extraction"]
    if (record.metadata.get("case_cohort_state") != "failed"
            or record.metadata.get("case_cohort_error") != "invalid_extraction"
            or metadata.get("backend") != "codex"):
        raise ValueError("Study baseline needs an original evaluated or invalid-extraction response")
    version = metadata["cohort_contract"]["version"]
    public = cohort_extraction_input(record, raw, policy=parent_settings.cohort_policy, version=version)
    system, user, schema = cohort_prompt(version), json.dumps(public, ensure_ascii=False), cohort_schema(version)
    cli = metadata["model_provenance"]["cohort_extractor"]["adapter_version"]
    key = digest({"version": cli, "role": "cohort_extractor", "system": system, "user": user,
                  "schema": schema.model_json_schema(), "images": [],
                  "model": parent_settings.codex_generator_model, "adapter": 1})
    request = digest({"role": "cohort_extractor", "system": system, "user": user,
                      "schema": schema.model_json_schema(), "images": []})
    cache = parent / "agent_cache" / (key + ".json")
    ledger_path, events_path = parent / "codex_usage.json", parent / "inference_events.jsonl"
    ledger = read_json(ledger_path)
    events = [json.loads(line) for line in events_path.read_text().splitlines() if line]
    starts = {event["id"] for event in events if event.get("event") == "started"
              and event.get("role") == "cohort_extractor" and event.get("request_sha256") == request}
    if (not any(event.get("id") in starts and event.get("event") == "finished"
                and event.get("status") == "complete" for event in events)
            or not any(a.get("request") == key and a.get("role") == "cohort_extractor"
                       and a.get("status") == "complete" and a.get("accounted") for a in ledger["attempts"])):
        raise ValueError("Original failed extraction lacks matching completed request evidence")
    for path in (cache, ledger_path, events_path):
        watched[path.relative_to(parent).as_posix()] = _sha(path)
    return schema.model_validate(read_json(cache), strict=True).model_dump(mode="json")


def _sources(parent: Path, selected: list[str]):
    package = parent / "dataset"
    if verify_export(package)["schema_version"] != 4:
        raise ValueError("Binding study requires a verified schema 4 source package")
    manifest = read_json(package / "manifest.json")
    metadata = manifest["metadata"]
    if (not isinstance(metadata.get("cohort_contract"), dict)
            or "cohort_extractor" not in metadata.get("model_provenance", {})):
        raise ValueError("Study parent requires versioned source-cohort and model provenance")
    invocation = read_json(parent / "invocation.json")
    if (not isinstance(invocation, dict) or "settings" not in invocation
            or invocation.get("fingerprint") != digest({k: v for k, v in invocation.items() if k != "fingerprint"})
            or metadata.get("config_fingerprint") != invocation["fingerprint"]):
        raise ValueError("Parent package and invocation identity disagree")
    parent_settings = Settings.model_validate(invocation["settings"])
    watched = {"dataset/manifest.json": _sha(package / "manifest.json"),
               "invocation.json": _sha(parent / "invocation.json")}
    originals = [EvidenceRecord.model_validate(json.loads(line), strict=True)
                 for line in (package / "sources.jsonl").read_text().splitlines() if line]
    records, before = [], []
    for source_id in selected:
        matches = [r for r in originals if r.metadata.get("pmcid") == source_id]
        if len(matches) != 1:
            raise ValueError("Each development PMCID must identify exactly one verified source record")
        original = matches[0]
        info = original.metadata["case_cohort_xml"]
        raw = (package / info["path"]).read_bytes()
        response = _original_response(parent, original, raw, metadata, parent_settings, watched)
        issues = binding_issues(original, raw, response, version=BINDING_CASE_COHORT_VERSION)
        if not issues:
            raise ValueError("Selected source has no deterministic evidence-binding failure to study")
        baseline = original.metadata.get("case_cohort")
        before.append({"source_id": source_id, "evidence_id": original.id,
            "state": original.metadata["case_cohort_state"],
            "decision": baseline["decision"] if baseline else None,
            "error": original.metadata.get("case_cohort_error"),
            "original_response": response, "original_response_sha256": digest(response),
            "binding_issues": issues})
        record = original.model_copy(deep=True)
        for image in record.images:
            image.path = str((package / image.path).resolve())
        for item in record.metadata.get("image_provenance", []):
            item["original_path"] = str((package / item["original_path"]).resolve())
        for key in ("case_cohort", "case_cohort_state", "case_cohort_error", "case_cohort_execution"):
            record.metadata.pop(key, None)
        record.metadata["case_cohort_xml"]["path"] = str((package / info["path"]).resolve())
        records.append(record)
    return records, before, watched


def _without_certainty_quotes(value):
    if isinstance(value, dict):
        return {key: _without_certainty_quotes(item) for key, item in value.items()
                if key != "certainty_wording_evidence"}
    if isinstance(value, list):
        return [_without_certainty_quotes(item) for item in value]
    return value


def _attribution(record, old):
    execution = record.metadata.get("case_cohort_execution") or {}
    attempts = execution.get("attempts", {})
    initial = attempts.get("initial", {}).get("response")
    repair = attempts.get("repair")
    initial_decision = None
    initial_error = None
    if initial is not None:
        request = execution["request"]
        try:
            initial_decision = build_cohort_receipt(record,
                Path(record.metadata["case_cohort_xml"]["path"]).read_bytes(),
                policy=request["contract"]["policy"], extraction=initial,
                model_provenance=request["model_provenance"], version=request["contract"]["version"])["decision"]
        except ValueError:
            initial_error = "invalid_extraction"
    return {"fresh_initial_decision": initial_decision, "fresh_initial_error": initial_error,
        "fresh_initial_response_differs_from_historical":
            digest(initial) != old["original_response_sha256"] if initial is not None else None,
        "fresh_initial_changed_outside_certainty_quotes":
            _without_certainty_quotes(initial) != _without_certainty_quotes(old["original_response"])
            if initial is not None else None,
        "repair_attempted": repair is not None and repair["state"] != "pending",
        "repair_validated": repair is not None and repair["state"] == "complete"
            and execution.get("state") == "evaluated" and execution.get("repair_error") is None,
        "causal_medical_improvement_established": False}


def _study_metrics(rows):
    return {"fresh_initial_counts": dict(Counter(
                row["attribution"]["fresh_initial_decision"]["status"]
                if row["attribution"]["fresh_initial_decision"] else
                row["attribution"]["fresh_initial_error"] or "not_evaluated" for row in rows)),
        "repair_attempted_sources": [row["source_id"] for row in rows if row["attribution"]["repair_attempted"]],
        "repair_validated_sources": [row["source_id"] for row in rows if row["attribution"]["repair_validated"]],
        "fresh_initial_changed_outside_certainty_quotes_sources": [row["source_id"] for row in rows
            if row["attribution"]["fresh_initial_changed_outside_certainty_quotes"]]}


def _rows(records, before, phase_policy):
    rows = []
    for record, old in zip(records, before, strict=True):
        receipt = record.metadata.get("case_cohort")
        decision = receipt["decision"] if receipt else None
        allowed = (set(decision["eligible_image_indices"]) & set(
            record.metadata["case_phase"]["policy_image_indices"][phase_policy])) if decision else set()
        modalities = {b["modality"] for b in record.metadata["case_linkage"]["image_bindings"]
                      if b["image_index"] in allowed}
        rows.append({"source_id": old["source_id"], "evidence_id": record.id,
            "before": old, "after_state": record.metadata.get("case_cohort_state", "not_evaluated"),
            "after_decision": decision, "after_error": record.metadata.get("case_cohort_error"),
            "phase_and_cohort_image_indices": sorted(allowed),
            "has_existing_paired_modality_scope": "XR" in modalities and len(modalities) >= 2,
            "execution": record.metadata.get("case_cohort_execution"),
            "attribution": _attribution(record, old),
            "accepted_training_samples": 0, "independent_medical_truth_validated": False})
    return rows


def _completed(root, records, before, contract, phase_policy):
    result = read_json(root / "result.json")
    if result.get("result_sha256") != digest({k: v for k, v in result.items() if k != "result_sha256"}):
        raise ValueError("Study result checksum mismatch")
    for name, checksum in result["artifacts"].items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or _sha(root / path) != checksum:
            raise ValueError("Study artifact checksum mismatch")
    if (result.get("version") != STUDY_VERSION or result.get("source_count") != len(records)
            or any(result.get(key) != 0 for key in ("new_training_samples", "image_downloads", "qa_generation_calls"))
            or result.get("blind_holdout") is not False
            or result.get("independent_medical_validation") != "not_established"):
        raise ValueError("Study result exceeds its development-only contract")
    saved = [EvidenceRecord.model_validate(row, strict=True) for row in read_json(root / "records.json")]
    if len(saved) != len(records):
        raise ValueError("Study record count differs from verified sources")
    for original, row in zip(records, saved, strict=True):
        original_identity, saved_identity = original.model_dump(mode="json"), row.model_dump(mode="json")
        for value in (original_identity, saved_identity):
            for key in list(value["metadata"]):
                if key.startswith("case_cohort"):
                    value["metadata"].pop(key)
        if original_identity != saved_identity:
            raise ValueError("Study source differs from its immutable parent")
        validate_cohort_source(row, {"cohort_contract": contract,
            "model_provenance": result["model_provenance"]})
    if result["sources"] != _rows(saved, before, phase_policy):
        raise ValueError("Study outcomes differ from recomputed source decisions")
    counts = dict(Counter(row["after_decision"]["status"] if row["after_decision"] else row["after_state"]
                          for row in result["sources"]))
    if result.get("after_counts") != counts:
        raise ValueError("Study outcome counts disagree")
    if result.get("attribution_metrics") != _study_metrics(result["sources"]):
        raise ValueError("Study repair attribution disagrees with original responses")
    if result["model_usage"].get("backend") == "codex":
        ledger = read_json(root / "codex_usage.json")
        if (any(ledger.get(key) != result["model_usage"].get(key) for key in ("model_calls", "total_tokens", "cache_hits"))
                or ledger["model_calls"] != len(ledger["attempts"])
                or any(a.get("role") != "cohort_extractor" or not a.get("accounted") for a in ledger["attempts"])
                or ledger["total_tokens"] != sum(
                    sum(u["input_tokens"] + u["output_tokens"] for u in a.get("usage", []))
                    + a.get("conservative_token_charge", 0) for a in ledger["attempts"])):
            raise ValueError("Study model usage disagrees with its cohort-only ledger")
    return result


def study_cohort_bindings(parent_run: Path, settings: Settings, root: Path, *,
                          source_ids: list[str] | None = None, resume=False, runner=None):
    """At most five development sources, ten invocations and one repair each."""
    if (settings.cohort_repair_policy != "evidence_binding_once" or settings.cohort_policy == "off"
            or settings.max_model_calls > 10 or settings.max_total_tokens > 400000
            or (runner is None and settings.backend != "codex")):
        raise ValueError("Binding study requires enabled repair, Codex and limits of 10 calls / 400000 tokens")
    selected = list(DEVELOPMENT_SOURCE_IDS) if source_ids is None else list(source_ids)
    if (not 1 <= len(selected) <= 5 or len(set(selected)) != len(selected)
            or any(not isinstance(s, str) or not re.fullmatch(r"PMC[1-9][0-9]*", s) for s in selected)):
        raise ValueError("Specify one to five unique development PMCIDs")
    parent, root = Path(parent_run).resolve(), Path(root).resolve()
    if parent == root or root in parent.parents or parent in root.parents:
        raise ValueError("Study output must be isolated from its immutable parent")
    if not parent.is_dir() or not (parent / ".run.lock").is_file():
        raise ValueError("Study requires an existing parent run")
    if root.exists() and (not root.is_dir() or (not (root / "invocation.json").is_file() and any(root.iterdir()))):
        raise ValueError("Fresh study output must be empty")
    with RunLock(parent):
        records, before, watched = _sources(parent, selected)
        contract = cohort_contract(settings.cohort_policy, repair_policy=settings.cohort_repair_policy)
        request = {"version": STUDY_VERSION, "settings": settings.model_dump(mode="json"),
                   "source_ids": selected, "parent_files_sha256": watched,
                   "baseline_sha256": digest(before), "cohort_contract": contract,
                   "validation_mode": "fixture" if runner is not None else "live_development_study",
                   "qa_generation_enabled": False, "image_downloads_enabled": False}
        request["fingerprint"] = digest(request)
        with RunLock(root):
            invocation = root / "invocation.json"
            if invocation.exists():
                if not resume or read_json(invocation) != request:
                    raise ValueError("Resume requires the same study sources, contract and budgets")
            else:
                write_json(invocation, request)
            if (root / "result.json").exists():
                return _completed(root, records, before, contract, settings.phase_policy)
            owned = runner is None
            if runner is None:
                from .pipeline import make_runner
                runner = make_runner(settings, root)
            runner = InstrumentedRunner(runner, root)
            try:
                models = public_model_provenance(settings, runner)
                model = models["cohort_extractor"]
                path = root / "model_provenance.json"
                if path.exists() and read_json(path) != models:
                    raise ValueError("Study model provenance changed on resume")
                write_json(path, models)
                prepare_cohort_records(records, settings, root, model)
                stop = "development_sources_evaluated"
                for record in records:
                    try:
                        assess_cohort(record, settings, runner, root, model)
                    except BudgetExceeded:
                        stop = "model_budget_reached"
                        break
                rows = _rows(records, before, settings.phase_policy)
                write_json(root / "records.json", [r.model_dump(mode="json") for r in records])
                write_json(root / "before-after.json", rows)
                artifacts = {p.relative_to(root).as_posix(): _sha(p) for p in root.rglob("*")
                             if p.is_file() and p.name not in {".run.lock", "result.json"}}
                result = {"version": STUDY_VERSION, "status": "complete" if stop == "development_sources_evaluated" else "partial",
                    "purpose": "development_evidence_binding_study_not_medical_benchmark", "stop_reason": stop,
                    "source_count": len(records), "sources": rows,
                    "after_counts": dict(Counter(row["after_decision"]["status"] if row["after_decision"]
                        else row["after_state"] for row in rows)),
                    "attribution_metrics": _study_metrics(rows),
                    "limitations": ["These fixed sources were used for development, not blind medical evaluation.",
                        "A fresh v4 extraction precedes optional binding repair; historical differences cannot all be attributed to repair.",
                        "Source-cohort eligibility is not accepted QA, medical truth, or independent patient validation."],
                    "model_provenance": models, "model_usage": runner.stats,
                    "new_training_samples": 0, "image_downloads": 0, "qa_generation_calls": 0,
                    "independent_medical_validation": "not_established", "blind_holdout": False,
                    "artifacts": artifacts}
                result["result_sha256"] = digest(result)
                write_json(root / "result.json", result)
                return result
            finally:
                if owned:
                    runner.close()
