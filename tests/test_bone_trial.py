"""Bounded trial exercises use synthetic index/JATS/PNG and fixed model replies."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import shutil
import socket
from urllib.parse import parse_qs

import httpx
import pytest
from PIL import Image

from finetune_data_lab import bone_trial as trial
from finetune_data_lab import pipeline
from finetune_data_lab.bone_trial_sources import freeze_trial_candidates
from finetune_data_lab.demo import FixtureRunner
from finetune_data_lab.export import verify_export
from finetune_data_lab.models import EvidenceRecord, Settings, SourcesConfig, TaskSpec
from finetune_data_lab.storage import digest, read_json, write_json
from test_bone_trial_sources import material
from test_case_cohort import DIAGNOSIS, LOCATION, extraction
from test_case_evidence import xml


DESCRIPTION = "Synthetic source-retrieval engineering exercise, not medical validation."


def settings(benchmark, **kwargs):
    values = {"qa_contract": "image-claims-2", "cohort_policy": "source_reported_bone_centered_tumor",
        "cleaner": "builtin", "benchmark_manifest": str(benchmark), "split_ratios": (1., 0., 0.),
        "max_model_calls": 60, "max_total_tokens": 1_500_000, "retries": 0, "pairs_per_record": 1,
        "sources": SourcesConfig(enabled=["pmc"], pmc_pairing_mode="single_case",
            pmc_required_modalities=[], max_candidates=10, max_records=1, max_download_bytes=150_000_000)}
    values.update(kwargs)
    return Settings(**values)


def task():
    return TaskSpec(description=DESCRIPTION, queries=["synthetic bone tumor"], modality="radiograph CT MRI",
        disease="bone tumor", language="Chinese", population="human", target_count=10)


def original_xml(pmcid):
    raw = xml(figures=1, extra=f"<p>{LOCATION}</p>")
    raw = raw.replace(b"PMC123", pmcid.encode())
    raw = raw.replace(b"Biopsy reported a source diagnosis. This is reference evidence only.", DIAGNOSIS.encode())
    return raw.replace(b"</article-meta>", b'<permissions><license><license-p>https://creativecommons.org/licenses/by/4.0/</license-p></license></permissions></article-meta>')


class OriginalCloud:
    def __init__(self, *, doi=None, image_too_large=False):
        self.calls, self.doi, self.image_too_large = [], doi, image_too_large

    def handler(self, request):
        url = str(request.url); self.calls.append(url)
        if request.url.path == "/":
            pmcid = request.url.params["prefix"].rstrip(".")
            return httpx.Response(200, content=(f"<ListBucketResult><IsTruncated>false</IsTruncated>"
                f"<CommonPrefixes><Prefix>{pmcid}.1/</Prefix></CommonPrefixes></ListBucketResult>").encode())
        if request.url.path.startswith("/metadata/"):
            pmcid = request.url.path.rsplit("/", 1)[1].split(".")[0]
            prefix = f"https://pmc-oa-opendata.s3.amazonaws.com/{pmcid}.1/"
            return httpx.Response(200, json={"pmcid": pmcid, "license_code": "CC BY", "title": "Synthetic bone lesion case",
                "doi": self.doi, "xml_url": prefix + "article.xml", "media_urls": [prefix + "image1.png"]})
        if request.url.path.endswith("article.xml"):
            pmcid = request.url.path.split("/")[1].split(".")[0]
            return httpx.Response(200, content=original_xml(pmcid))
        assert request.url.path.endswith("image1.png"), "Unsupported original source request"
        if self.image_too_large:
            return httpx.Response(200, content=b"", headers={"Content-Length": "200000000"})
        stream = io.BytesIO()
        Image.new("RGB", (32, 24), (37, 71, 193)).save(stream, format="PNG")
        return httpx.Response(200, content=stream.getvalue())

    @property
    def transport(self): return httpx.MockTransport(self.handler)


def collection(tmp_path, monkeypatch, *, cloud=None, byte_limit=None):
    audit, bm = material(tmp_path, monkeypatch)
    selection_path = tmp_path / "selection.json"
    selection = freeze_trial_candidates(audit, selection_path, benchmark_manifest=bm, max_documents=10)
    config = settings(bm)
    if byte_limit is not None: config.sources.max_download_bytes = byte_limit
    cloud = cloud or OriginalCloud()
    collector = trial.TrialCollector(selection_path, transport=cloud.transport)
    root = tmp_path / "acquisition"
    records, issues = collector(task(), config, root)
    return root, records, issues, config, collector, selection, cloud


def all_hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*") if p.is_file() and p.name != ".run.lock"}


def no_network(*args, **kwargs): pytest.fail("Completed trial attempted HTTP or DNS")


def test_real_original_collection_receipt_and_zero_network_resume(tmp_path, monkeypatch):
    root, records, issues, config, collector, selection, cloud = collection(tmp_path, monkeypatch)
    assert len(records) == 1 and not issues
    record = records[0]
    assert record.metadata["pmcid"] == selection["selected_train_pmcids"][0]
    assert record.metadata["case_linkage"]["version"] == "pmc-single-case-4"
    assert record.patient_id is None and record.split == "train" and len(record.images) == 1
    receipt = trial.verify_trial_collection(task(), config, root, selection, records, issues)
    assert receipt["http_budget"]["http_attempts"] == 4 and len(cloud.calls) == 4
    assert receipt["holdout_documents_acquired"] == 0
    assert receipt["patient_identity"] == "unknown_not_inferred" and not receipt["medical_ground_truth_validated"]
    before = all_hashes(root)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(httpx.Client, "stream", no_network)
    resumed, resumed_issues = collector(task(), config, root)
    assert [r.model_dump(mode="json") for r in resumed] == [r.model_dump(mode="json") for r in records]
    assert resumed_issues == issues and all_hashes(root) == before


@pytest.mark.parametrize("asset", ["image", "xml", "preflight", "preflight_coherent", "checkpoint", "cursor", "record", "raw_http"])
def test_collection_rejects_tampered_source_and_coherent_checkpoint_edits(tmp_path, monkeypatch, asset):
    root, records, _, config, collector, _, _ = collection(tmp_path, monkeypatch)
    if asset == "image":
        path = Path(records[0].images[0].path); path.write_bytes(path.read_bytes() + b"tamper")
    elif asset == "xml":
        path = next((root / "documents").glob("*.xml")); path.write_bytes(path.read_bytes() + b" ")
    elif asset in {"preflight", "preflight_coherent"}:
        path = next((root / "preflights").glob("*.json")); obj = read_json(path)
        obj["status"] = "rejected"; write_json(path, obj)
        if asset == "preflight_coherent":
            receipt = read_json(root / "collection-receipt.json")
            receipt["preflight_files_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            receipt["receipt_sha256"] = digest({k:v for k,v in receipt.items() if k != "receipt_sha256"})
            write_json(root / "collection-receipt.json", receipt)
    elif asset == "raw_http":
        path = next((root / "http").glob("*.bin")); path.write_bytes(path.read_bytes() + b" ")
    else:
        state_path = root / "collection-state.json"; state = read_json(state_path)
        if asset == "checkpoint": state["next_document"] += 1
        if asset == "cursor":
            state["documents"][0]["pmcid"] = "PMC9999"
            state["checkpoint_sha256"] = digest({k:v for k,v in state.items() if k != "checkpoint_sha256"})
        if asset == "record":
            state["records"][0]["patient_id"] = state["records"][0]["source_id"]
            state["checkpoint_sha256"] = digest({k:v for k,v in state.items() if k != "checkpoint_sha256"})
        write_json(state_path, state)
        if asset in {"cursor", "record"}:
            receipt = read_json(root / "collection-receipt.json"); receipt["state_sha256"] = digest(state)
            receipt["receipt_sha256"] = digest({k:v for k,v in receipt.items() if k != "receipt_sha256"})
            write_json(root / "collection-receipt.json", receipt)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(httpx.Client, "stream", no_network)
    with pytest.raises((ValueError, RuntimeError)):
        collector(task(), config, root)


def test_original_doi_link_to_frozen_test_is_rejected_before_image_download(tmp_path, monkeypatch):
    audit, bm = material(tmp_path, monkeypatch)
    selection_path = tmp_path / "selection.json"
    selection = freeze_trial_candidates(audit, selection_path, benchmark_manifest=bm, max_documents=10)
    test_doc = next(r for r in selection["assignments"] if r["partition"] == "test")
    # The original DOI is discovered after freezing. A selected-index hint may
    # have omitted it, but it cannot erase a held-out article's known identity.
    test_doc["document_keys"].append("doi:10.1000/reserved")
    selection["selection_sha256"] = digest({k:v for k,v in selection.items() if k != "selection_sha256"})
    monkeypatch.setattr(trial, "verify_trial_candidates", lambda *a, **k: selection)
    cloud = OriginalCloud(doi="10.1000/reserved")
    config = settings(bm)
    records, _ = trial.TrialCollector(selection_path, transport=cloud.transport)(task(), config, tmp_path / "acquisition")
    assert not records and all(not url.endswith("image1.png") for url in cloud.calls)
    state = read_json(tmp_path / "acquisition/collection-state.json")
    assert all(d["reasons"][0]["reason"] == "original_document_connects_reserved_or_excluded_group" for d in state["documents"])


def test_budget_stops_partial_collection_without_qa_or_budget_reset(tmp_path, monkeypatch):
    cloud = OriginalCloud(image_too_large=True)
    root, records, _, config, collector, selection, _ = collection(tmp_path, monkeypatch, cloud=cloud, byte_limit=100000)
    assert not records
    receipt = trial.verify_trial_collection(task(), config, root, selection)
    assert receipt["stop_reason"] == "source_http_or_download_limit_reached"
    assert receipt["http_budget"]["http_attempts"] == 4
    assert not (root / "dataset").exists() and not list(root.glob("*.jsonl"))
    before = receipt["http_budget"].copy()
    assert collector(task(), config, root)[0] == []
    assert read_json(root / "collection-receipt.json")["http_budget"] == before


class ClinicalRunner(FixtureRunner):
    def __init__(self, production):
        super().__init__(); self.production, self.requests = production, []

    def structured(self, role, system, user, schema, images=None):
        self.calls += 1; self.requests.append((role, user, images or []))
        if role == "planner":
            return TaskSpec(description=DESCRIPTION, queries=["synthetic bone tumor"], modality="radiograph CT MRI",
                disease="bone tumor", population="human", language="English", target_count=999)
        if role == "cohort_extractor":
            record = EvidenceRecord.model_validate(read_json(self.production / "sources/collection-state.json")["records"][0])
            raw = (self.production / "sources/documents" / (record.metadata["case_linkage"]["xml_sha256"] + ".xml")).read_bytes()
            assert DIAGNOSIS in user and not images
            return schema.model_validate(extraction(record, raw))
        assert DIAGNOSIS not in user and "Exampleoma" not in user and "semantic_extraction" not in user
        payload = json.loads(user)
        if role == "generator":
            caption = payload["captions"][0]
            return schema(relevant=True, pairs=[{"question": "Describe the visible lesion appearance.", "labels": ["synthetic-only"],
                "claims": [{"id": "lesion", "text": caption["caption"], "image_indices": [0],
                    "evidence": [{"figure_id": caption["figure_id"], "quote": caption["caption"]}]}]}])
        candidate = payload.get("qa", payload)
        return schema(evidence_supported=True, visually_answerable=role == "visual_judge", answer_consistent=True,
            task_relevant=True, question_quality=5, reason="Fixed synthetic engineering response only.",
            claims=[{"claim_id": c["id"], "evidence_supported": True, "visually_answerable": role == "visual_judge",
                "answer_consistent": True, "reason": "Fixed synthetic engineering response only."} for c in candidate["claims"]])


def test_full_trial_original_collection_cohort_schema5_delivery_and_resume(tmp_path, monkeypatch):
    audit, bm = material(tmp_path, monkeypatch)
    root = tmp_path / "trial"; config = settings(bm); cloud = OriginalCloud()
    runner = ClinicalRunner(root / "production")
    result = trial.run_bone_trial(audit, DESCRIPTION, config, root, runner=runner, transport=cloud.transport)
    assert result["status"] == "partial" and result["production_result"]["accepted_count"] == 1
    assert [r[0] for r in runner.requests] == ["planner", "cohort_extractor", "generator", "evidence_judge", "visual_judge"]
    package = root / "production/dataset"
    verified = verify_export(package)
    assert verified["schema_version"] == 5 and verified["images_loaded"] == 1
    assert read_json(package / "manifest.json")["metadata"]["validation_mode"] == "fixture"
    actual_task = read_json(root / "production/task.json")
    assert actual_task["target_count"] == 10 and actual_task["language"] == "Chinese" and actual_task["population"] == "human"
    assert result["source_receipt"]["collected_records"] == 1 and result["source_receipt"]["holdout_documents_acquired"] == 0
    assert not result["clinical_test_set_ready"] and not result["training_started"]
    for name in ("trl/train.jsonl", "llamafactory/train.jsonl"):
        assert "Exampleoma" not in (package / name).read_text() and "Biopsy" not in (package / name).read_text()
    count = runner.calls; before = all_hashes(root)
    monkeypatch.setattr(socket, "getaddrinfo", no_network); monkeypatch.setattr(httpx.Client, "stream", no_network)
    assert trial.run_bone_trial(audit, DESCRIPTION, config, root, resume=True, runner=runner) == result
    assert runner.calls == count and all_hashes(root) == before
    portable = tmp_path / "portable-schema5"
    shutil.copytree(package, portable)
    shutil.rmtree(root)
    assert verify_export(portable)["valid"]


@pytest.mark.parametrize("change", ["contract", "calls", "tokens", "retries", "candidates", "records", "bytes", "cohort", "benchmark"])
def test_wrapper_enforces_new_recipe_and_explicit_phase_caps(tmp_path, change):
    config = settings(tmp_path / "benchmark.json")
    if change == "contract": config.qa_contract = "image-claims-1"
    if change == "calls": config.max_model_calls = 61
    if change == "tokens": config.max_total_tokens = 1_500_001
    if change == "retries": config.retries = 2
    if change == "candidates": config.sources.max_candidates = 61
    if change == "records": config.sources.max_records = 21
    if change == "bytes": config.sources.max_download_bytes = 150_000_001
    if change == "cohort": config.cohort_policy = "off"
    if change == "benchmark": config.benchmark_manifest = None
    with pytest.raises(ValueError, match="bounded budgets"):
        trial.run_bone_trial(tmp_path, DESCRIPTION, config, tmp_path / "trial", runner=FixtureRunner())


def test_cli_routes_config_task_and_resume_without_changing_target(tmp_path, monkeypatch, capsys):
    from finetune_data_lab import cli
    config_path = tmp_path / "config.yaml"
    config_path.write_text("qa_contract: image-claims-2\ncohort_policy: source_reported_bone_centered_tumor\nsources:\n  enabled: [pmc]\n  pmc_pairing_mode: single_case\n")
    task_path = tmp_path / "task.txt"; task_path.write_text(DESCRIPTION)
    received = {}
    def fake(audit, description, config, root, *, resume=False):
        received.update(audit=audit, description=description, config=config, root=root, resume=resume)
        return {"status": "partial", "production_result": {"target_count": 10}}
    monkeypatch.setattr(trial, "run_bone_trial", fake)
    result = cli.main(["run-bone-trial", str(tmp_path / "audit"), "--task-file", str(task_path),
        "--config", str(config_path), "--run-dir", str(tmp_path / "trial"), "--resume"])
    assert result == 2
    assert received["description"] == DESCRIPTION and received["resume"]
    assert received["config"].qa_contract == "image-claims-2"
    assert json.loads(capsys.readouterr().out)["production_result"]["target_count"] == 10
