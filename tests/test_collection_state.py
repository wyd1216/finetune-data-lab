"""Synthetic paged HTTP services; no original medical data or live requests."""
import hashlib
import io
import json
import copy
from pathlib import Path

import httpx
from PIL import Image
import pytest

from finetune_data_lab.collection_state import (VERSION, implementation_fingerprint,
    build_receipt, source_identity, verify_receipt)
from finetune_data_lab.models import Settings, SourcesConfig, TaskSpec
from finetune_data_lab.network import Fetcher
from finetune_data_lab.sources import collect_sources, verify_paged_collection
from finetune_data_lab.storage import digest, read_json, write_json


def settings(**changes):
    return Settings(retries=0, sources=SourcesConfig(
        enabled=["pmc"], pmc_collection_mode="paged", pmc_batch_candidates=2,
        max_candidates=10, max_records=20, max_download_bytes=100_000,
    ).model_copy(update=changes))


def task(queries=None):
    return TaskSpec(description="Synthetic paired image collection", modality="bone CT",
                    queries=queries or ["synthetic bone imaging"])


class Service:
    def __init__(self, ids, *, search_fault=None, source_fault=None):
        self.ids = ids
        self.search_fault = search_fault
        self.source_fault = source_fault
        self.requests = []
        self.searches = []
        self.listings = []

    def __call__(self, request):
        self.requests.append(str(request.url))
        path = request.url.path
        if path.endswith("esearch.fcgi"):
            offset, maximum = int(request.url.params["retstart"]), int(request.url.params["retmax"])
            term = request.url.params["term"]
            self.searches.append({"offset": offset, "maximum": maximum, "term": term})
            ids = self.ids if isinstance(self.ids, list) else next(v for k, v in self.ids.items() if f"({k})" in term)
            result = {"count": str(len(ids)), "idlist": ids[offset:offset + maximum]}
            if self.search_fault:
                self.search_fault(result, offset, maximum)
            return httpx.Response(200, json={"esearchresult": result})
        if path == "/":
            pmcid = request.url.params["prefix"].rstrip(".")
            self.listings.append(pmcid)
            if self.source_fault:
                response = self.source_fault(pmcid, "listing")
                if response is not None:
                    return response
            return httpx.Response(200, content=(f"<ListBucketResult><CommonPrefixes><Prefix>{pmcid}.1/"
                "</Prefix></CommonPrefixes></ListBucketResult>").encode())
        version = Path(path).stem if path.startswith("/metadata/") else path.split("/")[1]
        pmcid = version.split(".")[0]
        if self.source_fault:
            response = self.source_fault(pmcid, Path(path).suffix)
            if response is not None:
                return response
        base = f"https://pmc-oa-opendata.s3.amazonaws.com/{version}/"
        if path.endswith(".json"):
            return httpx.Response(200, json={"pmcid": pmcid, "license_code": "CC BY 4.0",
                "xml_url": base + "article.xml", "media_urls": [base + "F1.png"]})
        if path.endswith(".xml"):
            return httpx.Response(200, content=b'<article xmlns:xlink="http://www.w3.org/1999/xlink"><body>'
                b'<fig id="F1"><caption><p>CT shows a synthetic geometric shape.</p></caption>'
                b'<graphic xlink:href="F1"/></fig></body></article>')
        if path.endswith(".png"):
            stream = io.BytesIO()
            color = tuple(hashlib.sha256(pmcid.encode()).digest()[:3])
            Image.new("RGB", (8, 8), color).save(stream, format="PNG")
            return httpx.Response(200, content=stream.getvalue())
        pytest.fail(f"Unsupported synthetic route: {path}")


def client(root, cfg, service):
    return Fetcher(root / "cache" / "http", cfg.sources.max_download_bytes, retries=0,
        transport=httpx.MockTransport(service), resolver=lambda host: ["8.8.8.8"], min_interval=0)


def collect(root, cfg, service, subject=None):
    with client(root, cfg, service) as fetcher:
        return collect_sources(subject or task(), cfg, root, fetcher=fetcher)


def receipt(root):
    result = read_json(root / "collection_receipt.json")
    verify_receipt(result)
    assert result["receipt_sha256"] == digest({k: v for k, v in result.items() if k != "receipt_sha256"})
    state = read_json(root / "pmc_collection_state.json")
    assert result["state_sha256"] == state["state_sha256"]
    assert state["state_sha256"] == digest({k: v for k, v in state.items() if k != "state_sha256"})
    assert result["request_sha256"] == digest(state["request"])
    return result


def test_paged_batches_continue_from_offsets_and_share_candidate_budget(tmp_path):
    root = tmp_path / "sources"
    cfg = settings(max_candidates=5)
    service = Service([str(i) for i in range(1, 21)])
    records, issues = collect(root, cfg, service)
    assert [r.source_id for r in records] == [f"PMC{i}.1:F1" for i in range(1, 6)]
    assert issues == [] and service.listings == [f"PMC{i}" for i in range(1, 6)]
    assert [row["offset"] for row in service.searches] == [0, 2]
    report = receipt(root)
    assert report["stop_reason"] == "candidate_limit_reached"
    assert report["queries"][0]["next_offset"] == 5 and report["queries"][0]["observed_total"] == 20
    assert report["all_queries_observed_exhausted"] is False
    assert [b["candidates_after"] - b["candidates_before"] for b in report["batches"]] == [2, 2, 1]
    assert report["candidates_started"] == report["candidates_completed"] == 5
    assert report["implementation"] == implementation_fingerprint()


def test_terminal_resume_reuses_records_issues_and_download_ledger(tmp_path):
    root = tmp_path / "sources"; cfg = settings(max_candidates=3)
    service = Service([str(i) for i in range(1, 10)])
    first = collect(root, cfg, service)
    before = receipt(root)
    no_network = lambda request: pytest.fail("A completed collection must not restart discovery")
    assert collect(root, cfg, no_network) == first
    assert receipt(root) == before


def test_interrupted_candidate_is_reserved_once_completed_records_are_not_revisited(tmp_path):
    root = tmp_path / "sources"; cfg = settings(max_candidates=5)
    interrupted = False
    def fault(pmcid, stage):
        nonlocal interrupted
        if pmcid == "PMC3" and stage == "listing" and not interrupted:
            interrupted = True
            raise KeyboardInterrupt("synthetic crash")
    service = Service([str(i) for i in range(1, 9)], source_fault=fault)
    with pytest.raises(KeyboardInterrupt):
        collect(root, cfg, service)
    partial = receipt(root)
    assert partial["status"] == "interrupted" and partial["stop_reason"] is None
    assert partial["candidates_started"] == 3 and partial["candidates_completed"] == 2
    assert partial["records_collected"] == 2 and partial["pending_candidate"]["pmcid"] == "PMC3"
    before_bytes = partial["downloaded_bytes"]
    records, issues = collect(root, cfg, service)
    final = receipt(root)
    assert len(records) == 5 and issues == []
    assert final["candidates_started"] == final["candidates_completed"] == 5
    assert service.listings == ["PMC1", "PMC2", "PMC3", "PMC3", "PMC4", "PMC5"]
    assert final["downloaded_bytes"] >= before_bytes
    assert [b["candidates_after"] - b["candidates_before"] for b in final["batches"]] == [2, 2, 1]


def test_overlapping_queries_share_seen_ids_and_keep_page_cursors(tmp_path):
    root = tmp_path / "sources"; cfg = settings(max_candidates=9)
    subject = task(["first", "second"])
    service = Service({"first": ["1", "2", "3", "4"], "second": ["2", "3", "5", "6"]})
    records, issues = collect(root, cfg, service, subject)
    assert len(records) == 6 and issues == []
    assert len(service.listings) == len(set(service.listings)) == 6
    report = receipt(root)
    assert report["stop_reason"] == "query_results_exhausted"
    assert report["all_queries_observed_exhausted"] is True
    assert all(q["next_offset"] == q["observed_total"] == 4 for q in report["queries"])


@pytest.mark.parametrize("ids", [[], ["1", "2", "3"]])
def test_true_observed_query_exhaustion_requires_explicit_total(tmp_path, ids):
    root = tmp_path / "sources"; service = Service(ids)
    records, issues = collect(root, settings(), service)
    assert len(records) == len(ids) and issues == []
    report = receipt(root)
    assert report["stop_reason"] == "query_results_exhausted" and report["all_queries_observed_exhausted"]
    assert report["has_unknown_or_failed_queries"] is False


@pytest.mark.parametrize("fault", [
    lambda result, offset, maximum: result.pop("count"),
    lambda result, offset, maximum: result.update(count="unknown"),
    lambda result, offset, maximum: result.update(count="5", idlist=[]),
    lambda result, offset, maximum: result.update(count="50", idlist=["1"] * (maximum + 1)),
    lambda result, offset, maximum: result.update(idlist=["１"]),
])
def test_unknown_or_malformed_search_results_are_errors_not_exhaustion(tmp_path, fault):
    root = tmp_path / "sources"; service = Service(["1", "2"], search_fault=fault)
    records, issues = collect(root, settings(), service)
    assert records == [] and issues[0]["reason"] == "search_failed"
    report = receipt(root)
    assert report["stop_reason"] == "collection_errors"
    assert report["all_queries_observed_exhausted"] is False


def test_changed_remote_total_is_explicit_error_and_preserves_prior_records(tmp_path):
    root = tmp_path / "sources"
    def fault(result, offset, maximum):
        if offset:
            result["count"] = "21"
    records, issues = collect(root, settings(), Service([str(i) for i in range(1, 21)], search_fault=fault))
    assert len(records) == 2 and issues[-1]["reason"] == "search_failed"
    assert receipt(root)["stop_reason"] == "collection_errors"


def test_record_and_batch_limits_have_distinct_reasons(tmp_path):
    for name, cfg, expected, count in [
        ("records", settings(max_records=1), "record_limit_reached", 1),
        ("quota", settings(max_records_per_source={"pmc": 1}), "record_limit_reached", 1),
        ("batches", settings(pmc_max_batches=2), "batch_limit_reached", 4),
    ]:
        root = tmp_path / name
        records, _ = collect(root, cfg, Service([str(i) for i in range(1, 30)]))
        assert len(records) == count and receipt(root)["stop_reason"] == expected


def test_download_limit_retains_previous_records_and_cannot_reset_on_resume(tmp_path):
    root = tmp_path / "sources"; cfg = settings()
    def fault(pmcid, stage):
        if pmcid == "PMC2" and stage == ".png":
            return httpx.Response(200, content=b"x" * (cfg.sources.max_download_bytes + 1))
    service = Service(["1", "2", "3"], source_fault=fault)
    records, issues = collect(root, cfg, service)
    assert len(records) == 1 and issues[-1]["reason"] == "download_budget_exhausted"
    before = receipt(root)
    assert before["stop_reason"] == "download_limit_reached"
    assert before["downloaded_bytes"] > 0
    assert before["candidates_started"] == before["candidates_completed"] == 2
    assert collect(root, cfg, lambda request: pytest.fail("Terminal download cap must not retry")) == (records, issues)
    assert receipt(root) == before


def test_source_failure_preserves_good_records_and_is_not_global_exhaustion(tmp_path):
    root = tmp_path / "sources"
    def fault(pmcid, stage):
        if pmcid == "PMC2" and stage == ".json":
            return httpx.Response(404)
    records, issues = collect(root, settings(), Service(["1", "2", "3"], source_fault=fault))
    assert [r.source_id for r in records] == ["PMC1.1:F1", "PMC3.1:F1"]
    assert len(issues) == 1 and issues[0]["reason"] == "source_failed"
    report = receipt(root)
    assert report["stop_reason"] == "collection_errors" and report["all_queries_observed_exhausted"]


@pytest.mark.parametrize("partial", [False, True])
def test_failed_image_read_is_preserved_even_when_legacy_helper_catches_it(tmp_path, partial):
    root = tmp_path / "sources"; service = Service(["1"])
    def handler(request):
        path = request.url.path
        if path.endswith("F2.png") or (not partial and path.endswith("F1.png")):
            return httpx.Response(404)
        response = service(request)
        if partial and path.endswith(".json"):
            value = response.json(); value["media_urls"].append(value["media_urls"][0].replace("F1", "F2"))
            return httpx.Response(200, json=value)
        if partial and path.endswith(".xml"):
            return httpx.Response(200, content=response.content.replace(b"</body>",
                b'<fig id="F2"><caption><p>CT shows a second synthetic shape.</p></caption>'
                b'<graphic xlink:href="F2"/></fig></body>'))
        return response
    records, issues = collect(root, settings(), handler)
    assert len(records) == int(partial)
    assert any(i["reason"] == "unsupported_or_invalid_figure" for i in issues)
    report = receipt(root)
    assert report["stop_reason"] == "collection_errors"
    assert report["source_error_count"] == report["retrieval_failure_count"] == 1
    assert report["has_source_retrieval_failures"] is True
    assert report["retrieval_failures"][0]["pmcid"] == "PMC1"
    assert report["all_queries_observed_exhausted"] is True


def test_unsupported_figure_structure_is_not_invented_as_a_network_failure(tmp_path):
    root = tmp_path / "sources"; service = Service(["1"])
    def handler(request):
        response = service(request)
        if request.url.path.endswith(".xml"):
            return httpx.Response(200, content=response.content.replace(b'<graphic xlink:href="F1"/>', b""))
        return response
    records, issues = collect(root, settings(), handler)
    assert records == [] and any(i["reason"] == "unsupported_or_invalid_figure" for i in issues)
    report = receipt(root)
    assert report["stop_reason"] == "query_results_exhausted"
    assert report["retrieval_failure_count"] == report["source_error_count"] == 0


def test_repeated_page_identities_are_not_mistaken_for_new_query_coverage(tmp_path):
    root = tmp_path / "sources"
    def fault(result, offset, maximum):
        if offset:
            result["idlist"] = ["1", "2"]
    records, issues = collect(root, settings(), Service(["1", "2", "3", "4"], search_fault=fault))
    assert len(records) == 2 and issues[-1]["reason"] == "search_failed"
    report = receipt(root)
    assert report["stop_reason"] == "collection_errors" and not report["all_queries_observed_exhausted"]
    assert report["queries"][0]["next_offset"] == 2


def test_resume_skips_completed_unusable_version_and_reuses_reserved_candidate(tmp_path):
    root = tmp_path / "sources"; service = Service(["1"]); metadata_calls = []; interrupted = False
    def handler(request):
        nonlocal interrupted
        path = request.url.path
        if path == "/":
            return httpx.Response(200, content=b'<ListBucketResult><CommonPrefixes><Prefix>PMC1.2/</Prefix>'
                b'</CommonPrefixes><CommonPrefixes><Prefix>PMC1.1/</Prefix></CommonPrefixes></ListBucketResult>')
        if path.startswith("/metadata/"):
            metadata_calls.append(path)
            if path.endswith("PMC1.2.json"):
                return httpx.Response(200, json={"pmcid": "PMC1", "license_code": "CC BY-NC 4.0"})
            if not interrupted:
                interrupted = True
                raise KeyboardInterrupt("synthetic version interruption")
        return service(request)
    with pytest.raises(KeyboardInterrupt):
        collect(root, settings(), handler)
    state = read_json(root / "pmc_collection_state.json")
    assert state["pending"]["versions"][0]["reason"] == "license_not_allowed"
    records, issues = collect(root, settings(), handler)
    assert [r.source_id for r in records] == ["PMC1.1:F1"]
    assert metadata_calls.count("/metadata/PMC1.2.json") == 1
    assert metadata_calls.count("/metadata/PMC1.1.json") == 2
    assert len(issues) == 1 and issues[0]["reason"] == "license_not_allowed"
    assert receipt(root)["candidates_started"] == receipt(root)["candidates_completed"] == 1


def test_case_checkpoint_preserves_two_images_and_verifies_original_xml(tmp_path):
    root = tmp_path / "sources"; service = Service(["1"])
    xml = b'''<article article-type="case-report" xmlns:xlink="http://www.w3.org/1999/xlink">
    <front><article-meta><article-id pub-id-type="pmc">1</article-id><title-group>
    <article-title>Synthetic case</article-title></title-group></article-meta></front>
    <body><sec id="case"><title>Case presentation</title><p>A 30-year-old man presented with knee pain.</p>
    <p>Radiographs showed a round lesion (<xref ref-type="fig" rid="F1">Figure 1</xref>).</p>
    <p>Computed tomography showed the same lesion (<xref ref-type="fig" rid="F2">Figure 2</xref>).</p>
    <fig id="F1"><caption><p>Radiograph shows a round lesion.</p></caption><graphic xlink:href="F1"/></fig>
    <fig id="F2"><caption><p>Computed tomography shows a round lesion.</p></caption><graphic xlink:href="F2"/></fig>
    </sec></body></article>'''
    def handler(request):
        path = request.url.path
        if path.endswith(".xml"):
            return httpx.Response(200, content=xml)
        if path.endswith("F2.png"):
            stream = io.BytesIO(); Image.new("RGB", (8, 8), "red").save(stream, format="PNG")
            return httpx.Response(200, content=stream.getvalue())
        response = service(request)
        if path.endswith(".json"):
            value = response.json(); value["media_urls"].append(value["media_urls"][0].replace("F1", "F2"))
            return httpx.Response(200, json=value)
        return response
    cfg = settings(max_records=1, pmc_pairing_mode="single_case", pmc_required_modalities=["XR"])
    subject = task().model_copy(update={"modality": "radiograph CT"})
    records, issues = collect(root, cfg, handler, subject)
    assert len(records) == 1 and len(records[0].images) == 2 and issues == []
    assert records[0].patient_id is None
    verified = verify_paged_collection(subject, cfg, root, records, issues)
    identity = source_identity(records[0])
    assert verified["raw_source_identities"] == [identity]
    assert identity["case_linkage_sha256"] == records[0].metadata["case_linkage"]["linkage_sha256"]
    assert identity["xml_sha256"] == hashlib.sha256(xml).hexdigest()
    no_http = lambda request: pytest.fail("Completed case must not redownload")
    assert collect(root, cfg, no_http, subject) == (records, issues)
    document = root / "documents" / (hashlib.sha256(xml).hexdigest() + ".xml")
    document.write_bytes(b"changed source document")
    with pytest.raises(ValueError, match="XML checkpoint checksum"):
        collect(root, cfg, no_http, subject)


@pytest.mark.parametrize("change", ["task", "budget", "version", "checksum", "image", "ledger"])
def test_resume_mismatch_or_damaged_checkpoint_fails_before_network(tmp_path, change):
    root = tmp_path / "sources"; cfg = settings(max_candidates=1); subject = task()
    records, _ = collect(root, cfg, Service(["1", "2"]))
    if change == "task":
        subject = subject.model_copy(update={"disease": "changed scope"})
    elif change == "budget":
        cfg.sources.max_candidates = 2
    elif change in {"version", "checksum"}:
        state = read_json(root / "pmc_collection_state.json")
        if change == "version":
            state["version"] = "future"
            state["state_sha256"] = digest({k: v for k, v in state.items() if k != "state_sha256"})
        else:
            state["downloaded_bytes"] += 1
        write_json(root / "pmc_collection_state.json", state)
    elif change == "image":
        Path(records[0].images[0].path).write_bytes(b"corrupt fixture")
    elif change == "ledger":
        (root / "cache/http/download_ledger.json").unlink()
    with pytest.raises(ValueError):
        collect(root, cfg, lambda request: pytest.fail("Mismatched resume must fail before HTTP"), subject)


def test_legacy_defaults_do_not_change_dump_or_create_paged_state(tmp_path):
    source = SourcesConfig(enabled=["pmc"])
    assert not {"pmc_collection_mode", "pmc_batch_candidates", "pmc_max_batches"} & source.model_dump().keys()
    cfg = Settings(sources=source)
    def response(request):
        assert "retstart" not in request.url.params
        return httpx.Response(200, json={"esearchresult": {"idlist": []}})
    assert collect(tmp_path, cfg, response) == ([], [])
    assert not (tmp_path / "pmc_collection_state.json").exists()
    assert not (tmp_path / "collection_receipt.json").exists()


def test_paged_mode_rejects_mixed_connectors_even_when_validation_was_bypassed(tmp_path):
    cfg = settings()
    cfg.sources.enabled = ["pmc", "huggingface"]
    with pytest.raises(ValueError, match="only the PMC"):
        collect(tmp_path, cfg, lambda request: pytest.fail("No HTTP for unsupported mode"))


def test_completed_collection_verification_is_read_only_and_preserves_raw_roster(tmp_path, monkeypatch):
    root = tmp_path / "sources"; cfg = settings(max_candidates=2); subject = task()
    records, issues = collect(root, cfg, Service(["1", "2", "3"]), subject)
    snapshot = {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    monkeypatch.setattr("finetune_data_lab.sources.Fetcher", lambda *a, **k: pytest.fail("No HTTP client in verifier"))
    report = verify_paged_collection(subject, cfg, root, records, issues)
    assert report["raw_source_identities"] == [source_identity(record) for record in records]
    assert all(identity["case_linkage_sha256"] is None for identity in report["raw_source_identities"])
    assert snapshot == {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    later = records[0].model_copy(deep=True)
    later.split = "train"; later.group_id = "connected-group"
    later.metadata["new_audit_only_field"] = "later preprocessing"
    assert source_identity(later) == source_identity(records[0])


def test_zero_byte_connection_failure_has_an_explicit_verifiable_ledger(tmp_path):
    root = tmp_path / "sources"; cfg = settings(); subject = task()
    def no_connection(request):
        raise httpx.ConnectError("Synthetic disconnected source")
    records, issues = collect(root, cfg, no_connection, subject)
    assert records == [] and issues[0]["reason"] == "search_failed"
    report = verify_paged_collection(subject, cfg, root, records, issues)
    assert report["stop_reason"] == "collection_errors"
    assert report["downloaded_bytes"] == 0
    assert read_json(root / "cache/http/download_ledger.json") == {"downloaded_bytes": 0}


@pytest.mark.parametrize("change", ["state_missing", "receipt_missing", "ledger_missing", "ledger_reset",
    "receipt_checksum", "receipt_self_consistent_change", "raw_identity_change", "records", "record_order",
    "issues", "unfinished", "task", "image"])
def test_restored_raw_records_require_matching_completed_source_checkpoint(tmp_path, monkeypatch, change):
    root = tmp_path / "sources"; cfg = settings(max_candidates=2); subject = task()
    records, issues = collect(root, cfg, Service(["1", "2", "3"]), subject)
    state_path, receipt_path = root / "pmc_collection_state.json", root / "collection_receipt.json"
    ledger_path = root / "cache/http/download_ledger.json"
    if change == "state_missing":
        state_path.unlink()
    elif change == "receipt_missing":
        receipt_path.unlink()
    elif change == "ledger_missing":
        ledger_path.unlink()
    elif change == "ledger_reset":
        write_json(ledger_path, {"downloaded_bytes": 0})
    elif change.startswith("receipt_") or change == "raw_identity_change":
        report = read_json(receipt_path)
        if change == "receipt_checksum":
            report["stop_reason"] = "query_results_exhausted"
        elif change == "raw_identity_change":
            report["raw_source_identities"][0]["image_sha256"] = ["a" * 64]
        else:
            report["limitations"].append("Self-consistent but not derived from the completed state")
        if change != "receipt_checksum":
            report["receipt_sha256"] = digest({k: v for k, v in report.items() if k != "receipt_sha256"})
            verify_receipt(report)  # Portable self-check alone is deliberately insufficient.
        write_json(receipt_path, report)
    elif change == "records":
        records[0].evidence = "Changed paired evidence"
    elif change == "record_order":
        records.reverse()
    elif change == "issues":
        issues.append({"source": "pmc", "source_id": "PMC1", "reason": "invented_issue"})
    elif change == "unfinished":
        state = read_json(state_path)
        state.update(status="interrupted", stop_reason=None)
        state["state_sha256"] = digest({k: v for k, v in state.items() if k != "state_sha256"})
        write_json(state_path, state); write_json(receipt_path, build_receipt(state))
    elif change == "task":
        subject = subject.model_copy(update={"disease": "changed disease"})
    elif change == "image":
        Path(records[0].images[0].path).write_bytes(b"corrupt original")
    snapshot = {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    monkeypatch.setattr("finetune_data_lab.sources.Fetcher", lambda *a, **k: pytest.fail("No HTTP client in verifier"))
    with pytest.raises(ValueError):
        verify_paged_collection(subject, cfg, root, records, issues)
    assert snapshot == {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("change", ["version", "field_missing", "started", "reason", "implementation",
    "roster_count", "roster_duplicate", "roster_unseen_source", "roster_sha", "batch_budget", "failure_count", "query"])
def test_portable_receipt_rejects_rehashed_but_inconsistent_claims(tmp_path, change):
    root = tmp_path / "sources"
    collect(root, settings(max_candidates=2), Service(["1", "2", "3"]))
    report = copy.deepcopy(receipt(root))
    if change == "version":
        report["version"] = "pmc-collection-state-future"
    elif change == "field_missing":
        report.pop("raw_source_identities")
    elif change == "started":
        report["candidates_started"] = 3
    elif change == "reason":
        report["stop_reason"] = "query_results_exhausted"
    elif change == "implementation":
        report["implementation"]["files_sha256"]["sources.py"] = "a" * 64
    elif change == "roster_count":
        report["raw_source_identities"].pop()
    elif change == "roster_duplicate":
        report["raw_source_identities"][1] = copy.deepcopy(report["raw_source_identities"][0])
    elif change == "roster_unseen_source":
        report["raw_source_identities"][0]["source_id"] = "PMC10.1:F1"
    elif change == "roster_sha":
        report["raw_source_identities"][0]["image_sha256"] = ["malformed"]
    elif change == "batch_budget":
        report["batches"][0]["remaining_record_limit"] += 1
    elif change == "failure_count":
        report["retrieval_failure_count"] = 1
    elif change == "query":
        report["queries"][0]["query"] = "changed declared query"
    report["receipt_sha256"] = digest({k: v for k, v in report.items() if k != "receipt_sha256"})
    with pytest.raises(ValueError):
        verify_receipt(report)
