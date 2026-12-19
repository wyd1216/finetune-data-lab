"""Bounded diagnosis continuation: original splits, retained evidence and new-only usage."""
from __future__ import annotations
import copy
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
import json
import time
from pydantic import Field, model_validator
from typing import Literal
import yaml
from .bone_diagnosis import (DiagnosisConfig, DiagnosisFetcher, ReusingFetcher, DurableInference,
    split_targets, original_keys, partition_conflict, _all_document_groups, _preflight_document_groups,
    _resume_document_evidence, _outcome_splits, _validate_retained_accepted, _apply_document_gate, _close_document_keys,
    _record_bytes_overlap, _checkpoint, _load_state, _extract_case)
from .case_diagnosis import (VERSION, SPLITS, source_payload, export_diagnosis, verify_diagnosis_export, sha, rows)
from .diagnosis_sources import (preflight_pmc_document, assemble_single_case, inspect_single_case,
    predownload_screen, VERSION as SOURCE_VERSION, SECTION_VERSION)
from .bone_trial_sources import verify_trial_candidates
from .clinical_trial_network import TrialFetcher
from .models import TaskSpec, EvidenceRecord
from .sources import _pmc_licensed_figures
from .storage import read_json, write_json, digest, RunLock
from .quality import exclude_benchmark_groups, inspect_image
from .source_isolation import reserved_bytes
from .codex_backend import CodexRunner
from .ai import BudgetExceeded, ModelError
from .network import DownloadLimit, FetchError

EXECUTION_VERSION = "case-diagnosis-continuation-1"
RECOVERABLE_PREFLIGHT = {"human_case_context_unconfirmed", "ambiguous_case_sections",
    "unsupported_case_article_type", "missing_single_patient_narrative", "original_license_not_allowed"}

class ExpansionConfig(DiagnosisConfig):
    continue_from: str
    parser_development_documents: list[str] = Field(default_factory=list)
    queue_policy: Literal["balanced-1", "holdout-priority-1", "training-priority-1"] = "balanced-1"
    source_contract: Literal["diagnosis-original-jats-1", "diagnosis-original-jats-2"] = SOURCE_VERSION
    ranking_policy: Literal["index-1", "task-first-1"] = "index-1"
    screening_policy: Literal["standard", "original-figure-first-1"] = "standard"
    data_scope: Literal["cc-by-or-cc0", "noncommercial-research"] = "cc-by-or-cc0"

    @model_validator(mode="after")
    def license_scope(self):
        if any("-nc" in v for v in self.allowed_licenses) and self.data_scope != "noncommercial-research":
            raise ValueError("NC sources require an explicit separate research scope")
        return self


def parent_chain(path):
    result, seen = [], set()
    while path:
        path = Path(path).resolve()
        if path in seen:
            raise ValueError("Cyclic diagnosis parent chain")
        seen.add(path)
        verify_diagnosis_export(path / "dataset")
        report = read_json(path / "report.json")
        if sha(path / "dataset/manifest.json") != report["dataset_manifest_sha256"]:
            raise ValueError("Parent diagnosis package changed")
        _load_state(path / "state.json")
        result.append(path)
        path = read_json(path / "invocation.json")["config"].get("continue_from")
    return result


def continuation_queue(selection, config, chain):
    latest = {}
    attempted = set()
    last_parent = {}
    for parent in reversed(chain):
        for outcome in _load_state(parent / "state.json")["outcomes"]:
            if outcome["status"] != "skipped":
                latest[outcome["pmcid"]] = outcome
                last_parent[outcome["pmcid"]] = parent
        for p in (parent / "collected").glob("*.json"):
            if read_json(p).get("records"):
                attempted.add(p.stem)
    recoverable = {pmcid for pmcid, o in latest.items() if pmcid not in attempted
        and o.get("reason", "").startswith("preflight:")
        and set(o["reason"][10:].split(",")) <= RECOVERABLE_PREFLIGHT}
    # Revisit a mechanical old-contract rejection only once. Never repurchase a
    # semantic extraction/review failure or reprocess a new-contract preflight.
    for parent in chain:
        if read_json(parent / "invocation.json").get("execution_version") in {EXECUTION_VERSION, "case-diagnosis-research-1", "case-diagnosis-research-2", "case-diagnosis-research-3", "case-diagnosis-research-4"}:
            recoverable -= {o["pmcid"] for o in _load_state(parent / "state.json")["outcomes"]}
    # Reconsider only license-only rejections newly covered by explicit scope.
    # Raw evidence and previous receipts are untouched; semantic failures never
    # get a second model attempt merely because licenses or scheduling changed.
    if config.data_scope == "noncommercial-research":
        from .sources import normalize_license
        for pmcid, outcome in latest.items():
            if pmcid in attempted or outcome.get("reason") not in {
                    "preflight:cloud_license_not_allowed", "preflight:original_license_not_allowed"}:
                continue
            parent = last_parent[pmcid]
            old = set(read_json(parent / "invocation.json")["config"]["allowed_licenses"])
            new = set(config.allowed_licenses)
            receipt = read_json(parent / "preflights" / (pmcid + ".json"))
            required = set(receipt.get("versioned_licenses", []))
            if required:
                newly_covered = required <= new and not required <= old
            else:
                category = normalize_license(receipt.get("metadata", {}).get("license_code", ""))
                families = lambda values: {v.rsplit("-", 1)[0] for v in values} | values
                newly_covered = category in families(new) and category not in families(old)
            if newly_covered:
                recoverable.add(pmcid)
    if config.source_contract == SECTION_VERSION:
        for pmcid, outcome in latest.items():
            if (pmcid in attempted or outcome["split"] != "train" or outcome.get("reason") not in {
                    "preflight:ambiguous_case_sections", "preflight:no_supported_referenced_radiology_figures"}):
                continue
            receipt = read_json(last_parent[pmcid] / "preflights" / (pmcid + ".json"))
            if receipt.get("case_linkage_version") == SECTION_VERSION:
                continue
            raw = Path(receipt["original_xml_path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != receipt["original_xml_sha256"]:
                raise ValueError(f"Cached JATS checksum changed for {pmcid}")
            try:
                document = inspect_single_case(raw, version=SECTION_VERSION)
            except ValueError:
                continue
            # Only a changed section selection warrants a new preflight.
            if (len(document["case_sections"]) > 1 or outcome["reason"] == "preflight:ambiguous_case_sections"):
                recoverable.add(pmcid)
    if config.screening_policy == "original-figure-first-1":
        # A document interrupted before collection can use the new batch's budget.
        # Once media was assembled, inference might already have been attempted.
        recoverable.update(
            pmcid for pmcid, outcome in latest.items()
            if outcome["split"] == "train" and pmcid not in attempted
            and outcome.get("reason", "").startswith("DownloadLimit:")
        )
    lists = {}
    for split in SPLITS:
        candidates = [a for a in selection["assignments"] if a["partition"] == split
            and (a["pmcid"] not in latest or a["pmcid"] in recoverable)
            and not a["exclusion_reasons"]
            and not (split == "test" and a["pmcid"] in config.parser_development_documents)]
        def priority(a):
            hints = a["index_hint_priority"]
            # Hints affect source selection only, never reference validity.
            # Under research scope CC BY is no longer an eligibility proxy.
            if config.ranking_policy == "task-first-1" and len(hints) == 9:
                hints = [hints[i] for i in (1, 2, 3, 4, 5, 8, 6, 0, 7)]
            return (a["pmcid"] not in recoverable, tuple(-float(x) for x in hints), digest(a))
        candidates.sort(key=priority)
        lists[split] = candidates
    result = []
    schedules = {
        "holdout-priority-1": ("test", "validation", "test", "validation", "train"),
        "balanced-1": ("test", "validation", "train", "train", "train"),
        "training-priority-1": ("train",) * 8 + ("validation", "test"),
    }
    schedule = schedules[config.queue_policy]
    while any(lists.values()) and len(result) < config.max_documents:
        for split in schedule:
            if lists[split] and len(result) < config.max_documents:
                result.append(lists[split].pop(0))
    return result


def _collect(preflight, task, settings, root, fetcher, issues):
    # The source preflight already checked every selected original figure's
    # rights, actual narrative references, and media mapping.
    settings = settings.model_copy(deep=True)
    settings.sources.pmc_pairing_mode = "figure"
    metadata = copy.deepcopy(preflight["metadata"])
    metadata["media_urls"] = [u for f in preflight["figures"] for u in f["media_urls"]]
    figures = _pmc_licensed_figures(preflight["pmcid"], preflight["prefix"], metadata,
                                   task, settings, root, fetcher, issues)
    selected = {f["figure_id"] for f in preflight["figures"]}
    figures = [f for f in figures if f.metadata["figure_id"] in selected]
    assembled, errors = assemble_single_case(Path(preflight["original_xml_path"]).read_bytes(),
                                             figures, xml_url=preflight["xml_url"],
                                             version=preflight.get("case_linkage_version", SOURCE_VERSION))
    issues.extend(errors)
    return assembled


def _parent_document_groups(chain):
    groups = []
    seen = set()

    def add(keys):
        group = tuple(sorted({k for k in keys if isinstance(k, str)}))
        if group and group not in seen:
            seen.add(group)
            groups.append(list(group))

    for parent in reversed(chain):
        parent_state = _load_state(parent / "state.json")
        for group in parent_state.get("document_groups", []):
            add(group)
        for case in parent_state.get("accepted", []):
            add(case.get("document_keys", []))
        preflights_dir = parent / "preflights"
        if preflights_dir.is_symlink():
            raise ValueError(f"Symlinked preflights directory is not allowed: {preflights_dir}")
        for path in sorted(preflights_dir.glob("*.json")):
            if path.is_symlink():
                raise ValueError(f"Symlinked preflight receipt is not allowed: {path}")
            preflight = read_json(path)
            add([*original_keys(preflight), f"pmcid:{path.stem}"])
    return groups


def prior_state(chain):
    head_state = _load_state(chain[0] / "state.json")
    cases = copy.deepcopy(head_state["accepted"])
    pixels, documents = {}, {}
    blocked_pixels = set(head_state.get("blocked_pixels", []))
    blocked_documents = set(head_state.get("blocked_documents", []))
    doc_key_sets = []
    doc_pixels = defaultdict(set)
    pixel_docs = defaultdict(set)
    for parent in reversed(chain):
        parent_state = _load_state(parent / "state.json")
        blocked_pixels.update(parent_state.get("blocked_pixels", []))
        blocked_documents.update(parent_state.get("blocked_documents", []))
        for group in parent_state.get("document_groups", []):
            key_set = set(group)
            if key_set:
                doc_key_sets.append(key_set)
        for case in parent_state.get("accepted", []):
            case_keys = set(case.get("document_keys", []))
            case_pmcid = case.get("record", {}).get("metadata", {}).get("pmcid")
            if isinstance(case_pmcid, str):
                case_keys.add(f"pmcid:{case_pmcid}")
            if case_keys:
                doc_key_sets.append(case_keys)
        for key, meta in parent_state.get("seen_documents", {}).items():
            if isinstance(key, str) and isinstance(meta, dict) and isinstance(meta.get("split"), str):
                owner = {"pmcid": meta.get("pmcid"), "split": meta["split"]}
                if isinstance(owner["pmcid"], str):
                    doc_key_sets.append({key, f"pmcid:{owner['pmcid']}"})
                if key in documents and documents[key]["split"] != owner["split"]:
                    blocked_documents.add(key)
                    continue
                documents.setdefault(key, owner)
        outcomes = _outcome_splits(parent_state["outcomes"])
        preflights_dir = parent / "preflights"
        if preflights_dir.is_symlink():
            raise ValueError(f"Symlinked preflights directory is not allowed: {preflights_dir}")
        for path in sorted(preflights_dir.glob("*.json")):
            if path.is_symlink():
                raise ValueError(f"Symlinked preflight receipt is not allowed: {path}")
            preflight = read_json(path)
            keys = original_keys(preflight)
            doc_key_sets.append(set(keys) | {f"pmcid:{path.stem}"})
            if path.stem in outcomes:
                owner = {"pmcid": path.stem, "split": outcomes[path.stem]}
                for key in keys:
                    if key in documents and documents[key]["split"] != owner["split"]:
                        blocked_documents.add(key)
                        continue
                    documents.setdefault(key, owner)
        for path in sorted((parent / "collected").glob("*.json")):
            for record in read_json(path).get("records", []):
                for image in record["images"]:
                    key = inspect_image(image["path"], image["sha256"])["pixel_sha256"]
                    doc_pixels[path.stem].add(key)
                    pixel_docs[key].add(path.stem)
                    if key in pixels and pixels[key] != path.stem:
                        blocked_pixels.add(key)
                        continue
                    pixels.setdefault(key, path.stem)
    # Joint fixpoint closure across pixel-collision edges and document-key edges
    # so legacy parents lacking blocklists quarantine all connected pixels and keys.
    changed = True
    while changed:
        changed = False
        for p in list(blocked_pixels):
            for doc in pixel_docs.get(p, ()):
                doc_key = f"pmcid:{doc}"
                if doc_key not in blocked_documents:
                    blocked_documents.add(doc_key)
                    changed = True
                extra_pixels = doc_pixels.get(doc, set()) - blocked_pixels
                if extra_pixels:
                    blocked_pixels |= extra_pixels
                    changed = True
        for key_set in doc_key_sets:
            if key_set & blocked_documents:
                extra_docs = key_set - blocked_documents
                if extra_docs:
                    blocked_documents |= extra_docs
                    changed = True
        for doc_key in list(blocked_documents):
            if doc_key.startswith("pmcid:"):
                doc = doc_key.split(":", 1)[1]
                extra_pixels = doc_pixels.get(doc, set()) - blocked_pixels
                if extra_pixels:
                    blocked_pixels |= extra_pixels
                    changed = True
    # Fail closed only when a retained accepted case participates in a conflict or blocklist.
    _validate_retained_accepted(
        cases, pixels, documents, blocked_pixels, blocked_documents, document_groups=doc_key_sets
    )
    return cases, pixels, documents, sorted(blocked_pixels), sorted(blocked_documents)


def load_config(path):
    return ExpansionConfig.model_validate(yaml.safe_load(Path(path).read_text()) or {})

def expand_bone_diagnosis(config: ExpansionConfig, task: str, run_dir: Path, *, resume=False,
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
    chain = parent_chain(config.continue_from)
    inherited, inherited_pixels, inherited_documents, inherited_blocked_pixels, inherited_blocked_documents = prior_state(chain)
    inherited_document_groups = _parent_document_groups(chain)
    for parent in chain:
        if read_json(parent / "invocation.json")["selection_sha256"] != sha(selection_path):
            raise ValueError("Continuation must preserve the full frozen candidate manifest")
    implementation = {name: sha(Path(__file__).with_name(name)) for name in (
        "bone_diagnosis_expansion.py", "diagnosis_sources.py", "bone_diagnosis.py", "case_diagnosis.py", "clinical_trial_network.py", "codex_backend.py",
        "sources.py", "case_evidence.py", "case_phase.py", "figure_gate.py", "quality.py",
        "source_isolation.py")}
    execution_version = "case-diagnosis-research-1" if config.data_scope == "noncommercial-research" else EXECUTION_VERSION
    if config.ranking_policy == "task-first-1":
        execution_version = "case-diagnosis-research-2"
    if config.source_contract == SECTION_VERSION:
        execution_version = "case-diagnosis-research-3"
    if config.screening_policy == "original-figure-first-1":
        execution_version = "case-diagnosis-research-4"
    invocation = {"version": VERSION, "execution_version": execution_version, "source_contract": config.source_contract,
                  "parents": {str(p): {n: sha(p / n) for n in ("report.json", "state.json", "invocation.json", "dataset/manifest.json")} for p in chain}, "config": config.model_dump(mode="json"), "task": task,
                  "selection_sha256": sha(selection_path), "benchmark_sha256": sha(benchmark_path),
                  "implementation": implementation, "targets": split_targets(config.target_cases)}
    invocation["fingerprint"] = digest(invocation)
    parents = []
    try:
        for name in dict.fromkeys([str(p / "http") for p in chain] + config.reusable_http):
            path = Path(name).resolve()
            contract = read_json(path / "ledger.json")["contract"]
            fetcher_type = DiagnosisFetcher if contract["version"] == DiagnosisFetcher.CONTRACT_VERSION else TrialFetcher
            parents.append(fetcher_type(path, max_bytes=contract["max_bytes"],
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
                for name in implementation:
                    destination = run_dir / "execution-code" / name
                    destination.parent.mkdir(exist_ok=True)
                    destination.write_bytes(Path(__file__).with_name(name).read_bytes())
                queue = continuation_queue(selection, config, chain)
                write_json(run_dir / "candidate-queue.json", {"assignments": queue, "selection_sha256": sha(selection_path)})
                _checkpoint(run_dir / "state.json", {"fingerprint": invocation["fingerprint"], "next": 0,
                    "outcomes": [], "accepted": inherited, "seen_pixels": inherited_pixels,
                    "seen_documents": inherited_documents, "blocked_pixels": inherited_blocked_pixels,
                    "blocked_documents": inherited_blocked_documents,
                    "document_groups": inherited_document_groups, "stop_reason": None})
            state = _load_state(run_dir / "state.json")
            state.setdefault("seen_pixels", {})
            state.setdefault("blocked_pixels", [])
            state.setdefault("seen_documents", {})
            state.setdefault("blocked_documents", [])
            state.setdefault("document_groups", [])
            if resume:
                merged_blocked_pixels = set(state["blocked_pixels"]) | set(inherited_blocked_pixels)
                for key, value in inherited_pixels.items():
                    if key in state["seen_pixels"] and state["seen_pixels"][key] != value:
                        merged_blocked_pixels.add(key)
                    state["seen_pixels"].setdefault(key, value)
                merged_blocked_docs = set(state["blocked_documents"]) | set(inherited_blocked_documents)
                for key, value in inherited_documents.items():
                    if key in state["seen_documents"]:
                        existing = state["seen_documents"][key]
                        if (not isinstance(existing, dict) or not isinstance(value, dict)
                                or not isinstance(existing.get("split"), str)
                                or not isinstance(value.get("split"), str)
                                or existing["split"] != value["split"]):
                            merged_blocked_docs.add(key)
                    else:
                        state["seen_documents"][key] = value
                for group in (*inherited_document_groups, *_preflight_document_groups(run_dir)):
                    if group not in state["document_groups"]:
                        state["document_groups"].append(group)
                state["blocked_pixels"] = sorted(merged_blocked_pixels)
                inherited_doc_links = [
                    [k, f"pmcid:{meta['pmcid']}"]
                    for k, meta in inherited_documents.items()
                    if isinstance(meta, dict) and isinstance(meta.get("pmcid"), str)
                ]
                closure_groups = [*_all_document_groups(state), *inherited_doc_links]
                merged_blocked_docs = _close_document_keys(merged_blocked_docs, closure_groups)
                state["blocked_documents"] = sorted(merged_blocked_docs)
                val_docs, val_blocked = _resume_document_evidence(
                    run_dir, state["outcomes"], state["seen_documents"], merged_blocked_docs
                )
                _validate_retained_accepted(
                    state["accepted"],
                    state["seen_pixels"],
                    val_docs,
                    merged_blocked_pixels,
                    val_blocked,
                    document_groups=closure_groups,
                )
            queue = read_json(run_dir / "candidate-queue.json")["assignments"]
            if queue != continuation_queue(selection, config, chain) or state["fingerprint"] != invocation["fingerprint"]:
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
                                allowed_licenses=config.allowed_licenses, output_root=run_dir / "sources",
                                version=config.source_contract)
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
                            raw_path = Path(preflight["original_xml_path"])
                            raw = raw_path.read_bytes()
                            if sha(raw_path) != preflight["original_xml_sha256"]:
                                raise ValueError("Original JATS changed")
                            if config.screening_policy == "original-figure-first-1":
                                screen = predownload_screen(preflight, raw)
                                write_json(run_dir / "predownload-screens" / (pmcid + ".json"), screen)
                                if not screen["eligible_to_collect"]:
                                    raise ValueError("predownload_no_diagnostic_radiology_images")
                            issues = []
                            records = _collect(preflight, task_spec, settings, run_dir / "sources", fetcher, issues)
                            write_json(run_dir / "collected" / (pmcid + ".json"),
                                       {"records": [r.model_dump(mode="json") for r in records], "issues": issues})
                            if len(records) != 1:
                                raise ValueError("no_supported_single_case:" + ",".join(i["reason"] for i in issues))
                            record = records[0]; record.split = split
                            record.metadata["diagnosis_task"] = task_spec.model_dump(mode="json")
                            kept, excluded = exclude_benchmark_groups([record], benchmark)
                            if not kept or _record_bytes_overlap(record, protected):
                                raise ValueError("frozen_benchmark_identity_overlap")
                            pixel_keys = [inspect_image(i.path, i.sha256)["pixel_sha256"] for i in record.images]
                            if len(set(pixel_keys)) != len(pixel_keys):
                                raise ValueError("duplicate_images_within_case")
                            collisions = {state["seen_pixels"][p] for p in pixel_keys if p in state["seen_pixels"] and state["seen_pixels"][p] != pmcid}
                            if collisions or set(pixel_keys) & set(state["blocked_pixels"]):
                                extra_pixels = {p for p, owner in state["seen_pixels"].items() if owner in collisions}
                                state["blocked_pixels"] = sorted(set(state["blocked_pixels"]) | set(pixel_keys) | extra_pixels)
                                evicted = [c for c in state["accepted"] if c["record"]["metadata"]["pmcid"] in collisions]
                                evicted_docs = {k for c in evicted for k in c["document_keys"]}
                                state["blocked_documents"] = sorted(_close_document_keys(
                                    set(state["blocked_documents"]) | set(keys) | evicted_docs,
                                    _all_document_groups(state),
                                ))
                                state["accepted"] = [c for c in state["accepted"] if c["record"]["metadata"]["pmcid"] not in collisions]
                                raise ValueError("duplicate_image_connected_case_quarantined")
                            state["seen_pixels"].update({p: pmcid for p in pixel_keys})
                            _checkpoint(run_dir / "state.json", state)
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
                            state["seen_pixels"].update({p: pmcid for p in pixel_keys})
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
                        "execution_version": execution_version, "data_scope": config.data_scope, "queue_policy": config.queue_policy,
                        "screening_policy": config.screening_policy, "inherited_cases": len(inherited),
                        "new_accepted_cases": sum(c["case_id"] not in {p["case_id"] for p in inherited} for c in state["accepted"]),
                        "parent_lineage": invocation["parents"], "targets": invocation["targets"], "accepted_cases": len(state["accepted"]), "case_splits": dict(counts),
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
                        (c["record"]["metadata"].get("diagnosis_linkage") or c["record"]["metadata"]["case_linkage"])["image_bindings"][i]["modality"]
                        for i in c["bindings"]["image_indices"]})) for c in state["accepted"]))
                    report["selected_unique_images"] = len({c["record"]["images"][i]["sha256"]
                        for c in state["accepted"] for i in c["bindings"]["image_indices"]})
                    report["clinical_context_cases"] = sum(bool(c["extraction"]["context"]) for c in state["accepted"])
                    calls, tokens = report["model_usage"]["model_calls"], report["model_usage"]["total_tokens"]
                    report["usage_per_accepted_case"] = {"calls": calls / report["new_accepted_cases"] if report["new_accepted_cases"] else None,
                                                        "reported_tokens": tokens / report["new_accepted_cases"] if report["new_accepted_cases"] else None}
                    export_diagnosis(state["accepted"], run_dir / "dataset", report)
                    report["dataset_manifest_sha256"] = sha(run_dir / "dataset/manifest.json")
                    write_json(run_dir / "report.json", report)
                    return report
                finally:
                    if runner: runner.close()
    finally:
        for parent in parents: parent.close()
