"""Versioned PMC collection checkpoints, separate from frozen legacy collection.

State tracks observations and resource use, not medical eligibility. The caller
holds the enclosing run lock; every checkpoint is an atomic, checksummed file.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

from .models import EvidenceRecord
from .storage import digest, read_json, write_json

VERSION = "pmc-collection-state-1"
STATE_FILE = "pmc_collection_state.json"
RECEIPT_FILE = "collection_receipt.json"
STOP_REASONS = {
    "candidate_limit_reached", "record_limit_reached", "download_limit_reached",
    "query_results_exhausted", "collection_errors", "batch_limit_reached",
}


def implementation_fingerprint() -> dict:
    """Task-independent identity for a paged run's invocation fingerprint."""
    directory = Path(__file__).parent
    files = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
             for name in ("collection_state.py", "sources.py")}
    return {"version": VERSION, "implementation_sha256": digest(files), "files_sha256": files}


def request_contract(task, settings, query_plan: list[dict], source_policy_version: str) -> dict:
    source = settings.sources
    limits = {"max_candidates": source.max_candidates,
              "max_records": min(source.max_records, source.max_records_per_source.get("pmc", source.max_records)),
              "max_download_bytes": source.max_download_bytes,
              "batch_candidates": source.pmc_batch_candidates, "max_batches": source.pmc_max_batches}
    return {"version": VERSION, "implementation": implementation_fingerprint(),
            "source_policy_version": source_policy_version, "task": task.model_dump(mode="json"),
            "sources": source.model_dump(mode="json"), "retries": settings.retries,
            "query_plan": query_plan, "limits": limits}


def _integer(value, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid collection state {label}")
    return value


def completed_records(root: Path, state: dict) -> list[EvidenceRecord]:
    records = [EvidenceRecord.model_validate(row, strict=True) for row in state["records"]]
    if len({row.id for row in records}) != len(records):
        raise ValueError("Duplicate collected record checkpoint identity")
    for record in records:
        for image in record.images:
            path = Path(image.path)
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("Collected image checkpoint is outside its source directory")
            if hashlib.sha256(path.read_bytes()).hexdigest() != image.sha256:
                raise ValueError("Collected image checkpoint checksum mismatch")
        linkage = record.metadata.get("case_linkage")
        if linkage:
            xml_sha = linkage.get("xml_sha256")
            if not isinstance(xml_sha, str) or not re.fullmatch(r"[a-f0-9]{64}", xml_sha):
                raise ValueError("Collected case checkpoint has no XML identity")
            path = root / "documents" / (xml_sha + ".xml")
            if hashlib.sha256(path.read_bytes()).hexdigest() != xml_sha:
                raise ValueError("Collected case XML checkpoint checksum mismatch")
    return records


def load_state(root: Path, request: dict) -> dict:
    path = root / STATE_FILE
    if not path.exists():
        return {"version": VERSION, "request": request, "request_sha256": digest(request),
                "status": "running", "stop_reason": None, "downloaded_bytes": 0,
                "seen": [], "completed": [], "pending": None, "records": [], "issues": [], "retrieval_failures": [],
                "queries": [{"plan": row, "offset": 0, "total": None, "exhausted": False,
                             "error": None, "page": None, "pages_fetched": 0,
                             "observed_ids": []} for row in request["query_plan"]],
                "batches": [], "active_batch": None, "next_query": 0}
    state = read_json(path)
    if (not isinstance(state, dict) or state.get("version") != VERSION or
            state.get("state_sha256") != digest({k: v for k, v in state.items() if k != "state_sha256"})):
        raise ValueError("Collection checkpoint version or checksum mismatch")
    if state.get("request") != request or state.get("request_sha256") != digest(request):
        raise ValueError("Paged collection resume requires identical task, queries, implementation and budgets")
    if state.get("status") not in {"running", "interrupted", "stopped"}:
        raise ValueError("Invalid collection checkpoint status")
    if (state.get("status") == "stopped") != (state.get("stop_reason") in STOP_REASONS):
        raise ValueError("Invalid collection checkpoint stop reason")
    for key in ("seen", "completed", "records", "issues", "queries", "batches", "retrieval_failures"):
        if not isinstance(state.get(key), list):
            raise ValueError(f"Invalid collection checkpoint {key}")
    _integer(state.get("downloaded_bytes"), "downloaded_bytes")
    _integer(state.get("next_query"), "next_query")
    if any(not isinstance(value, str) or not re.fullmatch(r"PMC[1-9][0-9]*", value) for value in state["seen"]):
        raise ValueError("Invalid considered PMC identity")
    if len(state["seen"]) != len(set(state["seen"])):
        raise ValueError("Duplicate considered PMC candidates")
    completed_ids = [row["pmcid"] for row in state["completed"]]
    pending = state.get("pending")
    considered = completed_ids + ([pending["pmcid"]] if pending else [])
    if len(considered) != len(set(considered)) or set(considered) != set(state["seen"]):
        raise ValueError("Candidate checkpoints do not conserve considered sources")
    if len(state["seen"]) > request["limits"]["max_candidates"]:
        raise ValueError("Collection checkpoint exceeds candidate budget")
    records = completed_records(root, state)
    if len(records) > request["limits"]["max_records"]:
        raise ValueError("Collection checkpoint exceeds record budget")
    linked_ids = [identifier for row in state["completed"] for identifier in row["record_ids"]]
    if sorted(linked_ids) != sorted(record.id for record in records):
        raise ValueError("Collected records are not bound to completed source candidates")
    if len(state["queries"]) != len(request["query_plan"]):
        raise ValueError("Collection checkpoint query count mismatch")
    for query, plan in zip(state["queries"], request["query_plan"], strict=True):
        if query.get("plan") != plan:
            raise ValueError("Collection checkpoint query plan mismatch")
        offset = _integer(query.get("offset"), "query offset")
        _integer(query.get("pages_fetched"), "query pages")
        total = query.get("total")
        if total is not None and offset > _integer(total, "query total"):
            raise ValueError("Collection query offset exceeds observed total")
        observed = query.get("observed_ids")
        if (not isinstance(observed, list) or len(observed) != len(set(observed))
                or any(not isinstance(i, str) or not re.fullmatch(r"[1-9][0-9]*", i) for i in observed)
                or len(observed) < offset or (total is not None and len(observed) > total)
                or type(query.get("exhausted")) is not bool
                or (query["exhausted"] and (total is None or offset != total))):
            raise ValueError("Invalid collection query observation history")
        page = query.get("page")
        if page is not None:
            if (not isinstance(page, dict) or not isinstance(page.get("ids"), list)
                    or offset != page["start"] + page["position"]
                    or not 0 <= page["position"] <= len(page["ids"])
                    or page["start"] + len(page["ids"]) != len(observed)
                    or observed[page["start"]:] != page["ids"]):
                raise ValueError("Invalid collection page cursor")
    if len(state["batches"]) > request["limits"]["max_batches"]:
        raise ValueError("Collection checkpoint exceeds batch budget")
    return state


def save_state(root: Path, state: dict, downloaded_bytes: int) -> None:
    if _integer(downloaded_bytes, "downloaded bytes") < state["downloaded_bytes"]:
        raise ValueError("Paged collection download ledger moved backwards")
    state["downloaded_bytes"] = downloaded_bytes
    state["state_sha256"] = digest({k: v for k, v in state.items() if k != "state_sha256"})
    write_json(root / STATE_FILE, state)


def source_identity(record: EvidenceRecord) -> dict:
    """Path-free identity of one raw source record; image ordering is retained.

    Later grouping, split assignment and audit-only metadata do not alter this
    identity. Case linkage remains bound even when only some images are trained.
    """
    linkage = record.metadata.get("case_linkage")
    if linkage is not None and (not isinstance(linkage, dict)
                                or not {"linkage_sha256", "xml_sha256"}.issubset(linkage)):
        raise ValueError("Invalid source case linkage identity")
    result = {"record_id": record.id, "source": record.source, "source_id": record.source_id,
              "image_sha256": [image.sha256 for image in record.images],
              "case_linkage_sha256": linkage["linkage_sha256"] if linkage is not None else None,
              "xml_sha256": linkage["xml_sha256"] if linkage is not None else None}
    _verify_source_identity(result)
    return result


def _verify_source_identity(identity: dict) -> None:
    if (not isinstance(identity, dict) or set(identity) != {
            "record_id", "source", "source_id", "image_sha256", "case_linkage_sha256", "xml_sha256"}
            or any(not isinstance(identity[k], str) or not identity[k] for k in ("record_id", "source", "source_id"))
            or identity["source"] != "pmc"
            or not isinstance(identity["image_sha256"], list) or not identity["image_sha256"]):
        raise ValueError("Invalid collection source identity")
    hashes = identity["image_sha256"]
    linkage, xml = identity["case_linkage_sha256"], identity["xml_sha256"]
    if (linkage is None) != (xml is None):
        raise ValueError("Incomplete collection case source identity")
    if linkage is not None:
        hashes = hashes + [linkage, xml]
    if any(not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value) for value in hashes):
        raise ValueError("Invalid collection source identity checksum")


def verify_receipt(receipt: dict) -> None:
    """Validate a portable receipt without reading a run, state, or network.

    The caller must separately bind this receipt to its invocation and collected
    records. A self-consistent receipt is an engineering claim, not source truth.
    """
    if (not isinstance(receipt, dict) or receipt.get("version") != VERSION
            or receipt.get("receipt_sha256") != digest({k: v for k, v in receipt.items() if k != "receipt_sha256"})):
        raise ValueError("Collection receipt version or checksum mismatch")
    try:
        for key in ("receipt_sha256", "request_sha256", "state_sha256", "query_plan_sha256"):
            if not isinstance(receipt[key], str) or not re.fullmatch(r"[a-f0-9]{64}", receipt[key]):
                raise ValueError("Invalid collection receipt digest")
        implementation = receipt["implementation"]
        files = implementation["files_sha256"]
        if (implementation["version"] != VERSION or set(files) != {"sources.py", "collection_state.py"}
                or any(not isinstance(v, str) or not re.fullmatch(r"[a-f0-9]{64}", v) for v in files.values())
                or implementation["implementation_sha256"] != digest(files)):
            raise ValueError("Invalid collection receipt implementation identity")
        if (receipt["collection_mode"] != "paged" or receipt["connector"] != "pmc"
                or receipt["automatic_source_discovery"] is not True
                or not isinstance(receipt["source_policy_version"], str)):
            raise ValueError("Invalid collection receipt source contract")
        status, reason = receipt["status"], receipt["stop_reason"]
        if status not in {"running", "interrupted", "stopped"} or (status == "stopped") != (reason in STOP_REASONS):
            raise ValueError("Invalid collection receipt termination state")
        if status != "stopped" and reason is not None:
            raise ValueError("Unfinished collection cannot declare a stop reason")
        limits = receipt["limits"]
        if set(limits) != {"max_candidates", "max_records", "max_download_bytes", "batch_candidates", "max_batches"}:
            raise ValueError("Invalid collection receipt budget fields")
        if any(_integer(value, "budget") == 0 for value in limits.values()):
            raise ValueError("Collection receipt budgets must be positive")
        started, completed = [_integer(receipt[k], k) for k in ("candidates_started", "candidates_completed")]
        records = _integer(receipt["records_collected"], "records_collected")
        downloaded = _integer(receipt["downloaded_bytes"], "downloaded_bytes")
        seen, pending = receipt["seen_source_ids"], receipt["pending_candidate"]
        if (not isinstance(seen, list) or len(seen) != started or len(set(seen)) != started
                or any(not isinstance(v, str) or not re.fullmatch(r"PMC[1-9][0-9]*", v) for v in seen)
                or completed + (pending is not None) != started
                or (pending is not None and pending["pmcid"] not in seen)
                or started > limits["max_candidates"] or records > limits["max_records"]):
            raise ValueError("Collection receipt does not conserve candidate/record budgets")
        identities = receipt["raw_source_identities"]
        if not isinstance(identities, list) or len(identities) != records:
            raise ValueError("Collection source identity roster count mismatch")
        for identity in identities:
            _verify_source_identity(identity)
            match = re.match(r"^(PMC[1-9][0-9]*)\.[1-9][0-9]*:", identity["source_id"])
            if match is None or match.group(1) not in seen:
                raise ValueError("Collection source identity is not a considered candidate")
        if (len({identity["record_id"] for identity in identities}) != records
                or len({identity["source_id"] for identity in identities}) != records):
            raise ValueError("Duplicate collection source identity")
        queries = receipt["queries"]
        if not isinstance(queries, list) or not queries:
            raise ValueError("Missing collection receipt query observations")
        for q in queries:
            offset = _integer(q["next_offset"], "query offset")
            _integer(q["pages_fetched"], "query pages")
            total = q["observed_total"]
            if total is not None and offset > _integer(total, "query total"):
                raise ValueError("Collection receipt query offset exceeds total")
            if (type(q["exhausted"]) is not bool or (q["exhausted"] and (total is None or total != offset))
                    or (q["error"] is not None and not isinstance(q["error"], str))
                    or any(not isinstance(q[key], str) or not q[key] for key in ("query", "query_strategy", "effective_query"))):
                raise ValueError("Invalid collection receipt query observation")
        plan = [{key: q[key] for key in ("query", "query_strategy", "effective_query")} for q in queries]
        if digest(plan) != receipt["query_plan_sha256"]:
            raise ValueError("Collection receipt query plan digest mismatch")
        if receipt["all_queries_observed_exhausted"] is not all(q["exhausted"] for q in queries):
            raise ValueError("Collection receipt exhaustion flag disagrees with queries")
        if receipt["has_unknown_or_failed_queries"] is not any(q["observed_total"] is None or q["error"] for q in queries):
            raise ValueError("Collection receipt unknown-query flag disagrees with queries")
        failures = receipt["retrieval_failures"]
        if not isinstance(failures, list):
            raise ValueError("Invalid collection receipt retrieval failures")
        for failure in failures:
            if (failure["kind"] not in {"retrieval_error", "download_limit"}
                    or not re.fullmatch(r"[a-f0-9]{64}", failure["request_sha256"])
                    or not isinstance(failure["error_type"], str)
                    or (failure["pmcid"] is not None and failure["pmcid"] not in seen)):
                raise ValueError("Invalid collection retrieval failure binding")
        failed_reads = [f for f in failures if f["kind"] == "retrieval_error"]
        source_errors = _integer(receipt["source_error_count"], "source errors")
        if (source_errors < len({f["pmcid"] for f in failed_reads if f["pmcid"] is not None})
                or _integer(receipt["query_error_count"], "query errors") != sum(bool(q["error"]) for q in queries)
                or _integer(receipt["retrieval_failure_count"], "retrieval failures") != len(failed_reads)
                or receipt["has_source_retrieval_failures"] is not bool(failed_reads)):
            raise ValueError("Collection receipt failure statistics disagree")
        batches, active = receipt["batches"], receipt["active_batch"]
        if not isinstance(batches, list) or len(batches) + (active is not None) > limits["max_batches"]:
            raise ValueError("Collection receipt exceeds batch budget")
        previous_candidates = previous_records = previous_bytes = 0
        page_count = 0
        for index, batch in enumerate(batches + ([active] if active is not None else [])):
            if (batch["index"] != index or batch["candidates_before"] != previous_candidates
                    or batch["records_before"] != previous_records or batch["downloaded_bytes_before"] < previous_bytes
                    or not 1 <= _integer(batch["candidate_limit"], "batch candidate limit") <= limits["batch_candidates"]
                    or batch["remaining_record_limit"] != limits["max_records"] - previous_records
                    or batch["remaining_download_limit"] != max(0, limits["max_download_bytes"] - batch["downloaded_bytes_before"])):
                raise ValueError("Collection batch budgets were reset or inconsistent")
            slots = batch["slots"]
            if not isinstance(slots, list) or not slots or len({s["index"] for s in slots}) != len(slots):
                raise ValueError("Invalid collection batch query slots")
            for slot in slots:
                if (not 0 <= _integer(slot["index"], "slot query") < len(queries)
                        or not 0 <= _integer(slot["used"], "slot used") <= _integer(slot["limit"], "slot limit")
                        or slot["limit"] == 0 or _integer(slot["pages_fetched"], "slot pages") > 1
                        or type(slot["done"]) is not bool):
                    raise ValueError("Invalid collection query slot budget")
            if sum(s["limit"] for s in slots) != batch["candidate_limit"]:
                raise ValueError("Collection batch allowance mismatch")
            previous_candidates += sum(s["used"] for s in slots)
            page_count += sum(s["pages_fetched"] for s in slots)
            if index < len(batches):
                if (batch["candidates_after"] != previous_candidates
                        or not previous_records <= batch["records_after"] <= records
                        or not batch["downloaded_bytes_before"] <= batch["downloaded_bytes_after"] <= downloaded):
                    raise ValueError("Collection batch cumulative counters disagree")
                previous_records, previous_bytes = batch["records_after"], batch["downloaded_bytes_after"]
        if previous_candidates != started or page_count != sum(q["pages_fetched"] for q in queries):
            raise ValueError("Collection receipt batch/query counts disagree")
        if active is None and previous_records != records:
            raise ValueError("Collection receipt batch record counts disagree")
        if status == "stopped" and (active is not None or pending is not None):
            raise ValueError("Stopped collection still has pending work")
        if ((reason == "candidate_limit_reached" and started != limits["max_candidates"])
                or (reason == "record_limit_reached" and records != limits["max_records"])
                or (reason == "batch_limit_reached" and len(batches) != limits["max_batches"])
                or (reason == "query_results_exhausted" and (not all(q["exhausted"] for q in queries)
                    or any(q["error"] for q in queries) or source_errors or failed_reads))
                or (reason == "collection_errors" and not (any(q["error"] for q in queries) or source_errors or failed_reads))):
            raise ValueError("Collection receipt stop reason disagrees with observed progress")
        if not isinstance(receipt["limitations"], list) or not all(isinstance(v, str) for v in receipt["limitations"]):
            raise ValueError("Invalid collection receipt limitations")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Malformed collection receipt structure") from exc


def build_receipt(state: dict) -> dict:
    """Derive a portable receipt without mutating state or reading/writing files."""
    limits = state["request"]["limits"]
    queries = [{"query": q["plan"]["query"], "query_strategy": q["plan"]["query_strategy"],
                "effective_query": q["plan"]["effective_query"], "next_offset": q["offset"],
                "observed_total": q["total"], "exhausted": q["exhausted"], "error": q["error"],
                "pages_fetched": q["pages_fetched"]} for q in state["queries"]]
    retrieval_errors = [row for row in state["retrieval_failures"] if row["kind"] == "retrieval_error"]
    failed_sources = {row["source_id"] for row in state["issues"] if row["reason"] == "source_failed"}
    failed_sources.update(row["pmcid"] for row in retrieval_errors if row["pmcid"] is not None)
    result = {"version": VERSION, "source_policy_version": state["request"]["source_policy_version"],
              "request_sha256": state["request_sha256"], "state_sha256": state["state_sha256"],
              "implementation": state["request"]["implementation"], "query_plan_sha256": digest(state["request"]["query_plan"]),
              "status": state["status"], "stop_reason": state["stop_reason"],
              "automatic_source_discovery": True, "collection_mode": "paged", "connector": "pmc",
              "limits": limits, "candidates_started": len(state["seen"]),
              "candidates_completed": len(state["completed"]), "pending_candidate": state["pending"],
              "records_collected": len(state["records"]), "downloaded_bytes": state["downloaded_bytes"],
              "raw_source_identities": [source_identity(EvidenceRecord.model_validate(row, strict=True))
                                        for row in state["records"]],
              "seen_source_ids": state["seen"], "batches": state["batches"],
              "active_batch": state["active_batch"], "queries": queries,
              "all_queries_observed_exhausted": all(q["exhausted"] for q in queries),
              "has_unknown_or_failed_queries": any(q["observed_total"] is None or q["error"] for q in queries),
              "source_error_count": len(failed_sources), "query_error_count": sum(bool(q["error"]) for q in queries),
              "retrieval_failures": state["retrieval_failures"],
              "retrieval_failure_count": len(retrieval_errors), "has_source_retrieval_failures": bool(retrieval_errors),
              "limitations": [
                  "Observed search totals overlap and describe mutable service results, not a count of eligible or unique medical cases.",
                  "query_results_exhausted means the recorded result pages were consumed; it does not assert global literature exhaustion.",
                  "Candidate, record and download budgets span all batches and restarts; cached HTTP reads do not consume new download bytes.",
                  "Collection precedes one final grouping/split and synthesis; it does not append to frozen training partitions."]}
    result["receipt_sha256"] = digest(result)
    verify_receipt(result)
    return result


def write_receipt(root: Path, state: dict) -> dict:
    result = build_receipt(state)
    write_json(root / RECEIPT_FILE, result)
    return result


def collection_contract_v2(*, source_policy_version: str | None = None) -> dict:
    """Additive v2 semantic contract decoupling rule changes from cosmetic source edits.

    Leaves v1 ``implementation_fingerprint()`` and ``verify_receipt()`` untouched.
    """
    from .ledger_sqlite import semantic_contract_v2

    directory = Path(__file__).parent
    rules = {
        "state_file": STATE_FILE,
        "receipt_file": RECEIPT_FILE,
        "stop_reasons": sorted(STOP_REASONS),
        "source_policy_version": source_policy_version,
    }
    return semantic_contract_v2(
        contract_version="pmc-collection-state-2",
        rules=rules,
        impl_paths=(directory / "collection_state.py", directory / "sources.py"),
    )
