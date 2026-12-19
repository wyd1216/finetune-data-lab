"""Bounded, resumable original-source to case-diagnosis pilot orchestration."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import time
from typing import Literal

from pydantic import Field
import yaml

from .ai import BudgetExceeded, ModelError
from .models import StrictModel, Settings, TaskSpec, EvidenceRecord
from .storage import digest, read_json, write_json, RunLock
from .clinical_trial_network import TrialFetcher
from .network import DownloadLimit, FetchError
from .bone_trial_sources import verify_trial_candidates, preflight_pmc_document
from .sources import _pmc_licensed_figures, canonical_document_keys
from .quality import exclude_benchmark_groups, inspect_image
from .source_isolation import reserved_bytes
from .codex_backend import CodexRunner
from .case_diagnosis import (VERSION, PROMPT_VERSION, SPLITS, EXTRACT_SYSTEM, REVIEW_SYSTEM,
    DiagnosisExtraction, DiagnosisReview, source_payload, validate_extraction, extraction_skeleton,
    export_diagnosis, verify_diagnosis_export, sha)


class DiagnosisConfig(StrictModel):
    contract: Literal["case-diagnosis-1"] = VERSION
    candidate_manifest: str = "runs/bone-clinical-trial-v1/candidate-manifest.json"
    benchmark_manifest: str = "../datasets/benchmarks/identity-union-v8.json"
    reusable_http: list[str] = Field(default_factory=list)
    target_cases: int = Field(default=20, ge=1, le=100)
    max_documents: int = Field(default=100, ge=1, le=100)
    max_http_attempts: int = Field(default=300, ge=1, le=300)
    max_download_bytes: int = Field(default=150_000_000, ge=1, le=150_000_000)
    max_model_calls: int = Field(default=120, ge=1, le=120)
    max_total_tokens: int = Field(default=3_000_000, ge=1, le=3_000_000)
    codex_generator_model: str | None = "gpt-6.1-sol"
    codex_judge_model: str | None = "gpt-6.1-sol"
    codex_timeout_seconds: int = Field(default=300, ge=1, le=1800)
    allowed_licenses: list[str] = Field(default_factory=lambda: ["cc-by-4.0", "cc-by-3.0", "cc0-1.0"])

    def settings(self):
        return Settings(backend="codex", cleaner="builtin", qa_contract="image-claims-2",
            max_model_calls=self.max_model_calls, max_total_tokens=self.max_total_tokens, retries=0,
            codex_generator_model=self.codex_generator_model, codex_judge_model=self.codex_judge_model,
            codex_timeout_seconds=self.codex_timeout_seconds,
            sources={"enabled": ["pmc"], "pmc_pairing_mode": "single_case", "pmc_required_modalities": [],
                     "max_records": 100, "max_candidates": 100,
                     "allowed_licenses": self.allowed_licenses, "max_download_bytes": self.max_download_bytes})


class DiagnosisFetcher(TrialFetcher):
    MAX_ATTEMPTS = 300
    CONTRACT_VERSION = "case-diagnosis-pmc-http-1"


class ReusingFetcher:
    """Read-only original HTTP reuse, with separate new-run transfer accounting."""
    def __init__(self, current, parents, path):
        self.current, self.parents, self.path = current, parents, path
        self.reused = read_json(path) if path.exists() else {}

    def get(self, url, *, max_bytes=20_000_000):
        key = hashlib.sha256(url.encode()).hexdigest()
        if key in self.current.state["cache"]:
            return self.current.get(url, max_bytes=max_bytes)
        for parent in self.parents:
            if key in parent.state["cache"]:
                raw = parent.get(url, max_bytes=max_bytes)
                receipt = {"url": url, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
                           "parent_cache": str(parent.root.resolve()),
                           "parent_ledger_sha256": sha(parent.ledger)}
                if key in self.reused and receipt != self.reused[key]:
                    raise ValueError("Reused original source receipt changed")
                if key not in self.reused:
                    self.reused[key] = receipt; write_json(self.path, self.reused)
                return raw
        return self.current.get(url, max_bytes=max_bytes)

    def json(self, url, *, max_bytes=10_000_000):
        return json.loads(self.get(url, max_bytes=max_bytes))


class DurableInference:
    """Save role input/response; never repurchase an interrupted unknown call."""
    def __init__(self, runner, root):
        self.runner, self.root = runner, Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def call(self, role, system, payload, schema, images=None):
        images = images or []
        request = {"version": PROMPT_VERSION, "role": role, "system": system, "payload": payload,
                   "schema": schema.model_json_schema(), "image_sha256": [i.sha256 for i in images]}
        key = digest(request); path = self.root / (key + ".json")
        for image in images:
            if sha(Path(image.path)) != image.sha256:
                raise ValueError("Inference image changed")
        if path.exists():
            saved = read_json(path)
            if saved["request"] != request:
                raise ValueError("Inference request identity differs")
            if saved["status"] == "complete":
                if saved["response_sha256"] != digest(saved["response"]):
                    raise ValueError("Inference response checksum differs")
                return schema.model_validate(saved["response"], strict=True), key
            # Handle interruption after the backend persisted its response but
            # before this higher-level receipt committed. No new invocation.
            attempts = self.runner.ledger["attempts"][saved["attempt_start"]:]
            if len(attempts) == 1 and attempts[0].get("status") == "complete":
                cache = self.runner.cache / (attempts[0]["request"] + ".json")
                if cache.is_file():
                    response = schema.model_validate(read_json(cache), strict=True)
                    saved.update(status="complete", response=response.model_dump(mode="json"), recovered=True)
                    saved["response_sha256"] = digest(saved["response"])
                    write_json(path, saved)
                    return response, key
            raise ModelError("Previous request incomplete/failed; no automatic repurchase")
        saved = {"request": request, "status": "started", "attempt_start": len(self.runner.ledger["attempts"])}
        write_json(path, saved); started = time.monotonic()
        try:
            result = self.runner.structured(role, system, json.dumps(payload, ensure_ascii=False), schema, images)
        except BudgetExceeded:
            # No call was purchased when the backend stops before invocation.
            if len(self.runner.ledger["attempts"]) == saved["attempt_start"]:
                path.unlink()
            raise
        except Exception:
            saved.update(status="failed", elapsed_seconds=time.monotonic() - started)
            write_json(path, saved)
            raise
        saved.update(status="complete", response=result.model_dump(mode="json"),
                     elapsed_seconds=time.monotonic() - started)
        saved["response_sha256"] = digest(saved["response"])
        write_json(path, saved)
        return result, key


def split_targets(target):
    if target == 20:
        return {"train": 14, "validation": 3, "test": 3}
    val = max(1, round(target * .15)) if target >= 3 else 0
    return {"train": target - 2 * val, "validation": val, "test": val}


def freeze_queue(selection, max_documents, parents):
    cached = set()
    for parent in parents:
        for value in parent.state["cache"].values():
            import re
            m = re.search(r"/(PMC[0-9]+)\.", value["url"])
            if m: cached.add(m.group(1))
    pools = {}
    for split in SPLITS:
        candidates = [x for x in selection["assignments"] if x["partition"] == split and not x["exclusion_reasons"]]
        pools[split] = sorted(candidates, key=lambda x: (
            -(split == "train" and x["pmcid"] in cached),
            tuple(-int(v) for v in x["index_hint_priority"]), digest(x["pmcid"])))
    result = []
    # Reserve opportunities for held-out references rather than spending every
    # request on training first. No ranking depends on model predictions.
    order = ["train"] * 3 + ["validation", "test"]
    while len(result) < max_documents and any(pools.values()):
        for split in order:
            if pools[split] and len(result) < max_documents:
                result.append(pools[split].pop(0))
    return result


def original_keys(preflight):
    return canonical_document_keys(preflight["pmcid"], preflight.get("metadata", {}).get("doi"),
        *[p.get("text") for p in preflight.get("original_attribution", {}).get("dois", [])])


def partition_conflict(keys, partition, selection):
    if set(keys) & set(selection.get("previous_development_global_document_keys", [])):
        return "previous_development_document"
    for row in selection["assignments"]:
        if row["partition"] != partition and set(keys) & set(row["document_keys"]):
            return "original_document_cross_partition"
    return None


def _close_document_keys(seeds, groups):
    """Expand a document key set to its transitive connected component."""
    component = set(seeds)
    normalized = [set(group) for group in groups if group]
    changed = True
    while changed:
        changed = False
        for group in normalized:
            if group & component and not group <= component:
                component |= group
                changed = True
    return component


def _all_document_groups(state):
    """Collect document key groups from document_groups, accepted cases, and seen_documents."""
    seen_docs = state.get("seen_documents", {})
    return [
        *state.get("document_groups", []),
        *(c["document_keys"] for c in state["accepted"]),
        *([k, f"pmcid:{meta['pmcid']}"] for k, meta in seen_docs.items()
          if isinstance(meta, dict) and isinstance(meta.get("pmcid"), str)),
    ]


def _preflight_document_groups(run_dir):
    """Recover document key groups from persisted preflight receipts on legacy resume."""
    preflights_dir = Path(run_dir) / "preflights"
    if preflights_dir.is_symlink():
        raise ValueError(f"Symlinked preflights directory is not allowed: {preflights_dir}")
    if not preflights_dir.is_dir():
        return []
    groups = []
    for path in sorted(preflights_dir.glob("*.json")):
        if path.is_symlink():
            raise ValueError(f"Symlinked preflight receipt is not allowed: {path}")
        preflight = read_json(path)
        group = sorted({*original_keys(preflight), f"pmcid:{path.stem}"})
        if group:
            groups.append(group)
    return groups


def _outcome_splits(outcomes):
    """Map pmcid to split from outcomes, rejecting conflicting partitions."""
    splits = {}
    for outcome in outcomes:
        if not (isinstance(outcome, dict) and isinstance(outcome.get("pmcid"), str)
                and isinstance(outcome.get("split"), str)):
            continue
        pmcid, split = outcome["pmcid"], outcome["split"]
        if pmcid in splits and splits[pmcid] != split:
            raise ValueError("Conflicting outcome partitions")
        splits[pmcid] = split
    return splits


def _resume_document_evidence(run_dir, outcomes, base_documents, base_blocked):
    """Build read-only validation documents and blocklist from outcomes and preflight receipts."""
    docs = dict(base_documents)
    blocked = set(base_blocked)
    outcome_splits = _outcome_splits(outcomes)
    preflights_dir = Path(run_dir) / "preflights"
    if preflights_dir.is_symlink():
        raise ValueError(f"Symlinked preflights directory is not allowed: {preflights_dir}")
    if preflights_dir.is_dir():
        for path in sorted(preflights_dir.glob("*.json")):
            if path.is_symlink():
                raise ValueError(f"Symlinked preflight receipt is not allowed: {path}")
            if path.stem in outcome_splits:
                owner = {"pmcid": path.stem, "split": outcome_splits[path.stem]}
                for key in original_keys(read_json(path)):
                    if key in docs and docs[key]["split"] != owner["split"]:
                        blocked.add(key)
                        continue
                    docs.setdefault(key, owner)
    return docs, blocked


def _validate_retained_accepted(cases, pixels, documents, blocked_pixels, blocked_documents, *,
                                document_groups=None, pixel_owner="pmcid"):
    """Fail closed when any retained accepted case conflicts with closed document/pixel ledgers or blocklists."""
    blocked_docs = set(blocked_documents)
    blocked_pix = set(blocked_pixels)
    all_groups = [
        *(document_groups or []),
        *(
            [*case.get("document_keys", []), f"pmcid:{case_pmcid}"]
            if isinstance(case_pmcid, str)
            else case.get("document_keys", [])
            for case in cases
            for case_pmcid in (case["record"]["metadata"].get("pmcid"),)
        ),
        *([k, f"pmcid:{meta['pmcid']}"] for k, meta in documents.items()
          if isinstance(meta, dict) and isinstance(meta.get("pmcid"), str)),
    ]
    accepted_pixels = {}
    accepted_docs = {}
    for case in cases:
        case_pmcid = case["record"]["metadata"].get("pmcid")
        case_split = case["split"]
        case_keys = set(case["document_keys"])
        seeds = case_keys | ({f"pmcid:{case_pmcid}"} if isinstance(case_pmcid, str) else set())
        component = _close_document_keys(seeds, all_groups)
        if component & blocked_docs:
            raise ValueError("Parent original document cross-partition conflict")
        for key in component:
            if key in accepted_docs and accepted_docs[key] != case_split:
                raise ValueError("Parent original document cross-partition conflict")
            accepted_docs[key] = case_split
            if key in documents and documents[key]["split"] != case_split:
                raise ValueError("Parent original document cross-partition conflict")
        owner = case["case_id"] if pixel_owner == "case_id" else case_pmcid
        for image in case["record"]["images"]:
            key = inspect_image(image["path"], image["sha256"])["pixel_sha256"]
            if key in blocked_pix:
                raise ValueError("Parent collected pixel alias requires quarantine")
            if accepted_pixels.setdefault(key, owner) != owner:
                raise ValueError("Parent collected pixel alias requires quarantine")
            if key in pixels and pixels[key] != owner:
                raise ValueError("Parent collected pixel alias requires quarantine")


def _apply_document_gate(state, pmcid, split, keys, selection):
    """Enforce append-only seen_documents, document_groups closure, and monotonic blocked_documents."""
    seen_docs = state.setdefault("seen_documents", {})
    blocked_docs = set(state.setdefault("blocked_documents", []))
    doc_groups = state.setdefault("document_groups", [])
    group = sorted(set(keys))
    if group and group not in doc_groups:
        doc_groups.append(group)
    # Include accepted cases and seen_docs owner links so legacy checkpoints
    # missing document_groups still close transitive edges across known records.
    all_groups = _all_document_groups(state)
    key_set = set(group)
    component = _close_document_keys(key_set, all_groups)
    conflict = partition_conflict(sorted(component), split, selection)
    known = [seen_docs[k] for k in component if k in seen_docs
             and (seen_docs[k]["pmcid"] != pmcid or seen_docs[k]["split"] != split)]
    if component & blocked_docs:
        conflict = conflict or "blocked_document_cross_partition"
    if any(v["split"] != split for v in known):
        conflict = conflict or "known_collected_document_cross_partition"
    connected = [c for c in state["accepted"] if set(c["document_keys"]) & component]
    if any(c["split"] != split for c in connected):
        conflict = "discovered_original_doi_cross_split"
    if conflict is not None:
        evicted = list(connected)
        remaining = [c for c in state["accepted"] if not (set(c["document_keys"]) & component)]
        tainted = set(component)
        changed = True
        while changed:
            changed = False
            next_remaining = []
            for case in remaining:
                case_keys = set(case["document_keys"])
                if case_keys & (tainted | blocked_docs):
                    tainted |= case_keys
                    evicted.append(case)
                    changed = True
                else:
                    next_remaining.append(case)
            remaining = next_remaining
        if tainted != component:
            tainted = _close_document_keys(tainted, all_groups)
        state["accepted"] = remaining
        state["blocked_documents"] = sorted(blocked_docs | tainted)
        if evicted and "seen_pixels" in state:
            evicted_owners = {c.get("case_id") for c in evicted} | {
                c.get("record", {}).get("metadata", {}).get("pmcid") for c in evicted
            }
            evicted_owners.discard(None)
            tainted_pixels = {p for p, owner in state["seen_pixels"].items() if owner in evicted_owners}
            if tainted_pixels:
                state["blocked_pixels"] = sorted(set(state.get("blocked_pixels", [])) | tainted_pixels)
        for key in keys:
            seen_docs.setdefault(key, {"pmcid": pmcid, "split": split})
        raise ValueError(conflict)
    if connected:
        for key in keys:
            seen_docs.setdefault(key, {"pmcid": pmcid, "split": split})
        raise ValueError("duplicate_original_document_group")
    for key in keys:
        seen_docs.setdefault(key, {"pmcid": pmcid, "split": split})


def _record_bytes_overlap(record, protected):
    protected_lower = {h.strip().lower() for h in protected if isinstance(h, str) and h.strip()}
    hashes = {image.sha256.strip().lower() for image in record.images
              if isinstance(image.sha256, str) and image.sha256.strip()}
    provenance = record.metadata.get("image_provenance")
    if isinstance(provenance, (list, tuple)):
        for item in provenance:
            if isinstance(item, dict) and isinstance(item.get("original_sha256"), str):
                val = item["original_sha256"].strip().lower()
                if val:
                    hashes.add(val)
    return bool(hashes & protected_lower)


def _checkpoint(path, value):
    value["state_sha256"] = digest({k: v for k, v in value.items() if k != "state_sha256"})
    write_json(path, value)


def _load_state(path):
    value = read_json(path)
    if value["state_sha256"] != digest({k: v for k, v in value.items() if k != "state_sha256"}):
        raise ValueError("Diagnosis checkpoint checksum differs")
    return value


def _extract_case(record, raw, inference):
    source = source_payload(record, raw)
    if not source["allowed_image_indices"]:
        raise ValueError("no_diagnostic_radiology_images")
    # Full deterministic gate receipts stay local; role sees only source facts.
    payload = {k: source[k] for k in ("contract", "passages", "figures", "allowed_image_indices")}
    if "source_contract" in source:
        payload["source_contract"] = source["source_contract"]
        payload["task"] = record.metadata["diagnosis_task"]
    extraction, extract_key = inference.call("cohort_extractor", EXTRACT_SYSTEM, payload, DiagnosisExtraction)
    audit = {"extraction_request": extract_key, "original_response": extraction.model_dump(mode="json"),
             "repair": None, "prompt_version": PROMPT_VERSION}
    if not extraction.eligible:
        raise ValueError("source_extraction_rejected:" + extraction.reason)
    try:
        bindings = validate_extraction(record, raw, extraction)
    except ValueError as exc:
        if str(exc) != "citation_not_unique_at_locator":
            raise
        repaired, repair_key = inference.call("cohort_extractor", EXTRACT_SYSTEM +
            "\nONE binding repair: change only quote strings to exact text at their existing locators. "
            "All diagnoses, decisions, selected indices, context text, timing and list lengths must remain identical.",
            {**payload, "original_response": extraction.model_dump(mode="json"), "error": str(exc)}, DiagnosisExtraction)
        if extraction_skeleton(repaired) != extraction_skeleton(extraction):
            raise ValueError("repair_changed_non_citation_semantics")
        audit["repair"] = {"request": repair_key, "reason": str(exc)}
        extraction = repaired
        bindings = validate_extraction(record, raw, extraction)
    selected = [record.images[i] for i in bindings["image_indices"]]
    review, review_key = inference.call("evidence_judge", REVIEW_SYSTEM,
        {**payload, "candidate": extraction.model_dump(mode="json"),
         "attached_image_original_indices": bindings["image_indices"]}, DiagnosisReview, selected)
    audit["review_request"] = review_key
    validate_extraction(record, raw, extraction, review)
    return extraction, review, bindings, audit


def run_bone_diagnosis(config: DiagnosisConfig, task: str, run_dir: Path, *, resume=False,
                       runner_factory=CodexRunner) -> dict:
    run_dir = Path(run_dir).resolve()
    if run_dir.exists() and not resume:
        raise ValueError("Existing diagnosis run requires --resume")
    if resume and not (run_dir / "invocation.json").is_file():
        raise ValueError("Cannot resume without invocation")
    selection_path = Path(config.candidate_manifest).resolve()
    selection = verify_trial_candidates(selection_path)
    benchmark_path = Path(config.benchmark_manifest).resolve()
    benchmark = read_json(benchmark_path)
    protected = reserved_bytes(benchmark)
    implementation = {name: sha(Path(__file__).with_name(name)) for name in (
        "bone_diagnosis.py", "case_diagnosis.py", "clinical_trial_network.py", "codex_backend.py",
        "sources.py", "case_evidence.py", "case_phase.py", "figure_gate.py", "quality.py",
        "source_isolation.py")}
    invocation = {"version": VERSION, "config": config.model_dump(mode="json"), "task": task,
                  "selection_sha256": sha(selection_path), "benchmark_sha256": sha(benchmark_path),
                  "implementation": implementation, "targets": split_targets(config.target_cases)}
    invocation["fingerprint"] = digest(invocation)
    parents = []
    try:
        for name in config.reusable_http:
            path = Path(name).resolve()
            contract = read_json(path / "ledger.json")["contract"]
            parents.append(TrialFetcher(path, max_bytes=contract["max_bytes"],
                max_attempts=contract["max_attempts"], retries=contract["retries"], offline=True))
        with RunLock(run_dir):
            if resume:
                if read_json(run_dir / "invocation.json") != invocation:
                    raise ValueError("Diagnosis inputs/configuration/implementation changed; use a new run")
                if (run_dir / "report.json").exists():
                    verify_diagnosis_export(run_dir / "dataset")
                    report = read_json(run_dir / "report.json")
                    if report["dataset_manifest_sha256"] != sha(run_dir / "dataset/manifest.json"):
                        raise ValueError("Completed diagnosis package changed")
                    return report
            else:
                write_json(run_dir / "invocation.json", invocation)
                queue = freeze_queue(selection, config.max_documents, parents)
                write_json(run_dir / "candidate-queue.json", {"assignments": queue, "selection_sha256": sha(selection_path)})
                _checkpoint(run_dir / "state.json", {"fingerprint": invocation["fingerprint"], "next": 0,
                    "outcomes": [], "accepted": [], "seen_pixels": {}, "blocked_pixels": [],
                    "seen_documents": {}, "blocked_documents": [], "document_groups": [], "stop_reason": None})
            state = _load_state(run_dir / "state.json")
            state.setdefault("seen_pixels", {})
            state.setdefault("blocked_pixels", [])
            state.setdefault("seen_documents", {})
            state.setdefault("blocked_documents", [])
            state.setdefault("document_groups", [])
            if resume:
                for group in _preflight_document_groups(run_dir):
                    if group not in state["document_groups"]:
                        state["document_groups"].append(group)
                val_docs, val_blocked = _resume_document_evidence(
                    run_dir, state["outcomes"], state["seen_documents"], state["blocked_documents"]
                )
                _validate_retained_accepted(
                    state["accepted"],
                    state["seen_pixels"],
                    val_docs,
                    state["blocked_pixels"],
                    val_blocked,
                    document_groups=state["document_groups"],
                    pixel_owner="case_id",
                )
            queue = read_json(run_dir / "candidate-queue.json")["assignments"]
            if queue != freeze_queue(selection, config.max_documents, parents) or state["fingerprint"] != invocation["fingerprint"]:
                raise ValueError("Diagnosis frozen queue changed")
            settings = config.settings()
            task_spec = TaskSpec(description=task, modality="radiograph CT MRI", disease="bone tumor or tumor-like bone lesion",
                language="Chinese", target_count=config.target_cases, queries=["bone tumor case report"])
            runner = None
            with DiagnosisFetcher(run_dir / "http", max_bytes=config.max_download_bytes,
                    max_attempts=config.max_http_attempts, retries=1) as transport:
                fetcher = ReusingFetcher(transport, parents, run_dir / "reused-http.json")
                try:
                    while state["next"] < len(queue):
                        counts = Counter(c["split"] for c in state["accepted"])
                        if all(counts[s] >= invocation["targets"][s] for s in SPLITS):
                            state["stop_reason"] = "target_reached"; break
                        usage = runner.stats if runner else state.get("model_usage", {})
                        if (transport.stats["http_attempts"] >= config.max_http_attempts
                                or transport.stats["accounted_bytes"] >= config.max_download_bytes
                                or usage.get("model_calls", 0) >= config.max_model_calls
                                or usage.get("total_tokens", 0) >= config.max_total_tokens):
                            state["stop_reason"] = "budget_exhausted"; break
                        assignment = queue[state["next"]]
                        pmcid, split = assignment["pmcid"], assignment["partition"]
                        if counts[split] >= invocation["targets"][split]:
                            state["outcomes"].append({"pmcid": pmcid, "split": split, "status": "skipped", "reason": "split_target_reached"})
                            state["next"] += 1; _checkpoint(run_dir / "state.json", state); continue
                        start = time.monotonic()
                        outcome = {"pmcid": pmcid, "split": split, "status": "rejected"}
                        print(json.dumps({"stage": "source", "pmcid": pmcid, "split": split,
                                          "accepted": dict(counts)}, ensure_ascii=False), flush=True)
                        try:
                            preflight = preflight_pmc_document(pmcid, fetcher,
                                allowed_licenses=config.allowed_licenses, output_root=run_dir / "sources")
                            write_json(run_dir / "preflights" / (pmcid + ".json"), preflight)
                            keys = original_keys(preflight)
                            if preflight["status"] != "preflight_passed":
                                try:
                                    _apply_document_gate(state, pmcid, split, keys, selection)
                                except ValueError as exc:
                                    if str(exc) != "duplicate_original_document_group":
                                        raise
                                raise ValueError("preflight:" + ",".join(r["reason"] for r in preflight["reasons"]))
                            _apply_document_gate(state, pmcid, split, keys, selection)
                            issues = []
                            records = _pmc_licensed_figures(pmcid, preflight["prefix"], preflight["metadata"],
                                task_spec, settings, run_dir / "sources", fetcher, issues)
                            write_json(run_dir / "collected" / (pmcid + ".json"),
                                       {"records": [r.model_dump(mode="json") for r in records], "issues": issues})
                            if len(records) != 1:
                                raise ValueError("no_supported_single_case:" + ",".join(i["reason"] for i in issues))
                            record = records[0]; record.split = split
                            kept, excluded = exclude_benchmark_groups([record], benchmark)
                            if not kept or _record_bytes_overlap(record, protected):
                                raise ValueError("frozen_benchmark_identity_overlap")
                            pixel_keys = [inspect_image(i.path, i.sha256)["pixel_sha256"] for i in record.images]
                            if len(set(pixel_keys)) != len(pixel_keys):
                                raise ValueError("duplicate_images_within_case")
                            collisions = {state["seen_pixels"][p] for p in pixel_keys if p in state["seen_pixels"]}
                            if collisions or set(pixel_keys) & set(state["blocked_pixels"]):
                                extra_pixels = {p for p, owner in state["seen_pixels"].items() if owner in collisions}
                                state["blocked_pixels"] = sorted(set(state["blocked_pixels"]) | set(pixel_keys) | extra_pixels)
                                evicted = [c for c in state["accepted"] if c["case_id"] in collisions]
                                evicted_docs = {k for c in evicted for k in c["document_keys"]}
                                state["blocked_documents"] = sorted(_close_document_keys(
                                    set(state["blocked_documents"]) | set(keys) | evicted_docs,
                                    _all_document_groups(state),
                                ))
                                state["accepted"] = [c for c in state["accepted"] if c["case_id"] not in collisions]
                                raise ValueError("duplicate_image_connected_case_quarantined")
                            raw_path = Path(preflight["original_xml_path"])
                            raw = raw_path.read_bytes()
                            if sha(raw_path) != preflight["original_xml_sha256"]:
                                raise ValueError("Original JATS changed")
                            source_payload(record, raw)  # Validate deterministic gates before inference.
                            if runner is None:
                                runner = runner_factory(settings, run_dir / "models")
                            inference = DurableInference(runner, run_dir / "model-requests")
                            extraction, review, bindings, audit = _extract_case(record, raw, inference)
                            request_keys = [audit["extraction_request"], audit["review_request"]]
                            if audit["repair"]:
                                request_keys.append(audit["repair"]["request"])
                            audit["requests"] = {key: read_json(run_dir / "model-requests" / (key + ".json"))
                                                 for key in request_keys}
                            case_id = "bone-diagnosis-" + digest({"document": keys, "case": record.source_id})[:24]
                            case = {"case_id": case_id, "group_id": assignment["group_key"], "split": split,
                                "document_keys": keys, "patient_id": None, "record": record.model_dump(mode="json"),
                                "xml_path": str(raw_path), "extraction": extraction.model_dump(mode="json"),
                                "review": review.model_dump(mode="json"), "bindings": bindings, "audit": audit,
                                "model_identity": {"generator": config.codex_generator_model,
                                    "reviewer": config.codex_judge_model, "cli": runner.stats.get("cli_version"),
                                    "independent_medical_validation": False}}
                            state["accepted"].append(case)
                            state["seen_pixels"].update({p: case_id for p in pixel_keys})
                            outcome.update(status="accepted", case_id=case_id, reference_type=extraction.reference_type,
                                           selected_images=len(bindings["image_indices"]))
                        except (BudgetExceeded, DownloadLimit) as exc:
                            outcome["reason"] = type(exc).__name__ + ":" + str(exc)
                            state["stop_reason"] = "budget_exhausted"
                        except (FetchError, ModelError, ValueError) as exc:
                            outcome["reason"] = str(exc)
                        outcome["elapsed_seconds"] = time.monotonic() - start
                        state["outcomes"].append(outcome); state["next"] += 1
                        if runner:
                            state["model_usage"] = runner.stats
                        _checkpoint(run_dir / "state.json", state)
                        print(json.dumps(outcome, ensure_ascii=False), flush=True)
                        if state["stop_reason"]: break
                    if state["stop_reason"] is None:
                        state["stop_reason"] = "candidate_limit_or_pool_exhausted"
                    _checkpoint(run_dir / "state.json", state)
                    counts = Counter(c["split"] for c in state["accepted"])
                    report = {"contract": VERSION, "status": "complete" if all(counts[s] == invocation["targets"][s] for s in SPLITS) else "partial",
                        "targets": invocation["targets"], "accepted_cases": len(state["accepted"]), "case_splits": dict(counts),
                        "gap": {s: invocation["targets"][s] - counts[s] for s in SPLITS}, "stop_reason": state["stop_reason"],
                        "reference_types": dict(Counter(c["extraction"]["reference_type"] for c in state["accepted"])),
                        "rejection_reasons": dict(Counter(o.get("reason", "") for o in state["outcomes"] if o["status"] == "rejected")),
                        "documents_considered": sum(o["status"] != "skipped" for o in state["outcomes"]),
                        "http": transport.stats, "reused_http_objects": len(fetcher.reused),
                        "model_usage": runner.stats if runner else state.get("model_usage", {"model_calls": 0, "total_tokens": 0}),
                        "reliable_patients": None, "examinations": None, "isolation": "frozen document/known DOI groups",
                        "medical_truth_validated": False, "framework_preprocessing": "not_run", "training_started": False,
                        "independent_medical_validation": False, "input_isolation_only": True}
                    report["modality_combinations"] = dict(Counter("+".join(sorted({
                        c["record"]["metadata"]["case_linkage"]["image_bindings"][i]["modality"]
                        for i in c["bindings"]["image_indices"]})) for c in state["accepted"]))
                    report["selected_unique_images"] = len({c["record"]["images"][i]["sha256"]
                        for c in state["accepted"] for i in c["bindings"]["image_indices"]})
                    report["clinical_context_cases"] = sum(bool(c["extraction"]["context"]) for c in state["accepted"])
                    calls, tokens = report["model_usage"]["model_calls"], report["model_usage"]["total_tokens"]
                    report["usage_per_accepted_case"] = {"calls": calls / len(state["accepted"]) if state["accepted"] else None,
                                                        "reported_tokens": tokens / len(state["accepted"]) if state["accepted"] else None}
                    export_diagnosis(state["accepted"], run_dir / "dataset", report)
                    report["dataset_manifest_sha256"] = sha(run_dir / "dataset/manifest.json")
                    write_json(run_dir / "report.json", report)
                    return report
                finally:
                    if runner: runner.close()
    finally:
        for parent in parents: parent.close()


def load_config(path):
    return DiagnosisConfig.model_validate(yaml.safe_load(Path(path).read_text()) or {})
