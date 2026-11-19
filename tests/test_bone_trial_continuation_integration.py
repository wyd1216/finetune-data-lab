"""Synthetic original-source batches; no medical reference or actual inference."""
import copy
import json
import socket

import httpx
import pytest

from finetune_data_lab import bone_trial as trial
from finetune_data_lab.case_cohort import cohort_schema
from finetune_data_lab.export import verify_export
from finetune_data_lab.models import EvidenceRecord
from finetune_data_lab.storage import digest, read_json, write_json
from test_bone_trial import (ClinicalRunner, DESCRIPTION, OriginalCloud, all_hashes,
                             no_network, original_xml, settings)
from test_bone_trial_sources import material
from test_case_cohort import extraction


class EntityRunner(ClinicalRunner):
    def structured(self, role, system, user, schema, images=None):
        if role != "cohort_extractor":
            return super().structured(role, system, user, schema, images=images)
        self.calls += 1
        self.requests.append((role, user, images or []))
        assert schema is cohort_schema("source-bone-centered-cohort-5")
        record = EvidenceRecord.model_validate(read_json(self.production / "sources/collection-state.json")["records"][0])
        raw = (self.production / "sources/documents" / (record.metadata["case_linkage"]["xml_sha256"] + ".xml")).read_bytes()
        value = extraction(record, raw)
        value.update(entity_groups=[{"entity_id":"entity", "entity_mention_raw":"Exampleoma",
                                     "entity_assertion_ids":["a1"]}], entity_attribute_links=[])
        return schema.model_validate(value)


def parent_trial(tmp_path, monkeypatch):
    audit, benchmark = material(tmp_path, monkeypatch)
    config = settings(benchmark, cohort_semantics="entity-attributes-1")
    parent = tmp_path / "parent"
    cloud = OriginalCloud()
    runner = EntityRunner(parent / "production")
    result = trial.run_bone_trial(audit, DESCRIPTION, config, parent,
                                 runner=runner, transport=cloud.transport)
    assert result["production_result"]["accepted_count"] == 1
    return audit, config, parent, result


def test_real_v5_batch_inherits_frozen_task_groups_and_zero_call_resume(tmp_path, monkeypatch):
    audit, config, parent, parent_result = parent_trial(tmp_path, monkeypatch)
    before = all_hashes(parent)
    verified = trial.verify_completed_trial_parent(parent)
    assert verified["receipt"] == parent_result["source_receipt"]
    assert all_hashes(parent) == before
    child = tmp_path / "child"
    cloud = OriginalCloud()
    runner = EntityRunner(child / "production")
    result = trial.run_bone_trial(audit, DESCRIPTION, config, child, continue_from=parent,
                                 runner=runner, transport=cloud.transport)
    assert result["status"] == "partial" and result["production_result"]["accepted_count"] == 1
    assert [request[0] for request in runner.requests] == ["cohort_extractor", "generator", "evidence_judge", "visual_judge"]
    assert read_json(child / "production/task.json") == read_json(parent / "production/task.json")
    selection = read_json(child / "candidate-manifest.json")
    assert selection["assignments"] == verified["selection"]["assignments"]
    considered = {row["pmcid"] for row in verified["state"]["documents"]}
    assert not considered.intersection(selection["selected_train_pmcids"])
    assert set(result["source_receipt"]["request"]["implementation_sha256"]) == set(trial.IMPLEMENTATION_FILES)
    assert "bone_trial_continuation.py" in result["source_receipt"]["request"]["implementation_sha256"]
    assert result["source_receipt"]["version"] == trial.VERSION
    assert result["continuation_usage"]["prior_http_attempts"] == 4
    assert result["continuation_usage"]["new_http_attempts"] == 4
    assert result["continuation_usage"]["previous_budget_refunded"] is False
    package = child / "production/dataset"
    metadata = read_json(package / "manifest.json")["metadata"]
    assert metadata["cohort_contract"]["version"] == "source-bone-centered-cohort-5"
    assert metadata["cohort_contract"]["execution_version"] == "source-cohort-execution-3"
    assert metadata["collection_receipt"]["version"] == "clinical-pmc-collection-2"
    assert verify_export(package)["audit_verified"]
    calls, child_before = runner.calls, all_hashes(child)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(httpx.Client, "stream", no_network)
    assert trial.run_bone_trial(audit, DESCRIPTION, config, child, continue_from=parent,
                                runner=runner, resume=True) == result
    assert runner.calls == calls and all_hashes(child) == child_before
    assert all_hashes(parent) == before
    assert trial.verify_completed_trial_parent(child)["result"] == result


@pytest.mark.parametrize("mutation", ["invocation", "task", "receipt", "cache", "result", "usage"])
def test_parent_tamper_rejected_before_source_or_model_dispatch(tmp_path, monkeypatch, mutation):
    audit, config, parent, _ = parent_trial(tmp_path, monkeypatch)
    if mutation == "invocation":
        path = parent / "trial-invocation.json"
        value = read_json(path); value["selection_sha256"] = "f" * 64; write_json(path,value)
    elif mutation == "task":
        path = parent / "production/task.json"
        value = read_json(path); value["disease"] = "different synthetic task"; write_json(path,value)
    elif mutation == "receipt":
        path = parent / "production/sources/collection-receipt.json"
        value = read_json(path); value["collected_records"] += 1; write_json(path,value)
    elif mutation == "cache":
        next((parent / "production/sources/http").glob("*.bin")).write_bytes(b"changed synthetic cache")
    elif mutation == "result":
        path = parent / "result.json"
        value = read_json(path); value["status"] = "complete"; write_json(path,value)
    else:
        # A fixture parent cannot be relabeled as a paid, unaccounted run.
        write_json(parent / "production/codex_usage.json", {"backend":"codex", "model_calls":999})
    runner = EntityRunner(tmp_path / "child/production")
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(httpx.Client, "stream", no_network)
    with pytest.raises((ValueError, RuntimeError)):
        trial.run_bone_trial(audit,DESCRIPTION,config,tmp_path / "child",continue_from=parent,runner=runner)
    assert runner.calls == 0 and not (tmp_path / "child").exists()


def test_child_cannot_write_inside_immutable_parent_even_when_rejected(tmp_path, monkeypatch):
    audit, config, parent, _ = parent_trial(tmp_path, monkeypatch)
    before = all_hashes(parent)
    with pytest.raises(ValueError, match="isolated"):
        trial.run_bone_trial(audit,DESCRIPTION,config,parent / "child",continue_from=parent,
                             runner=EntityRunner(parent / "child/production"))
    assert all_hashes(parent) == before and not (parent / "child").exists()


def test_descendant_cannot_write_inside_any_earlier_immutable_trial(tmp_path, monkeypatch):
    audit, config, parent, _ = parent_trial(tmp_path, monkeypatch)
    child = tmp_path / "child"
    trial.run_bone_trial(audit,DESCRIPTION,config,child,continue_from=parent,
        runner=EntityRunner(child / "production"),transport=OriginalCloud().transport)
    before = all_hashes(parent)
    with pytest.raises(ValueError,match="ancestors"):
        trial.run_bone_trial(audit,DESCRIPTION,config,parent / "nested",continue_from=child,
                             runner=EntityRunner(parent / "nested/production"))
    assert all_hashes(parent) == before and not (parent / "nested").exists()


def test_rejected_original_xml_missing_fails_without_reconstructing_parent(tmp_path, monkeypatch):
    audit, benchmark = material(tmp_path,monkeypatch)
    selected = trial.freeze_trial_candidates(audit,tmp_path / "preview.json",benchmark_manifest=benchmark,max_documents=10)
    rejected = selected["selected_train_pmcids"][0]
    class RejectFirstCloud(OriginalCloud):
        def handler(self,request):
            if request.url.path == f"/{rejected}.1/article.xml":
                self.calls.append(str(request.url))
                return httpx.Response(200,content=original_xml(rejected).replace(b'article-type="case-report"',b'article-type="research-article"'))
            return super().handler(request)
    config = settings(benchmark,cohort_semantics="entity-attributes-1")
    parent = tmp_path / "parent"
    trial.run_bone_trial(audit,DESCRIPTION,config,parent,
        runner=EntityRunner(parent / "production"),transport=RejectFirstCloud().transport)
    saved = read_json(parent / "production/sources/preflights" / (rejected + ".json"))
    assert saved["status"] == "rejected"
    from pathlib import Path
    original = Path(saved["original_xml_path"])
    original.unlink()
    before = all_hashes(parent)
    monkeypatch.setattr(socket,"getaddrinfo",no_network)
    monkeypatch.setattr(httpx.Client,"stream",no_network)
    with pytest.raises(ValueError,match="XML is missing"):
        trial.verify_completed_trial_parent(parent)
    assert all_hashes(parent) == before and not original.exists()


@pytest.mark.parametrize("mutation", [None,"call_count","total_tokens","input_tokens","unaccounted","pending","unknown_charge"])
def test_parent_codex_usage_recomputes_both_known_and_unknown_tokens(tmp_path,mutation):
    config = settings(tmp_path / "benchmark.json")
    attempt = {"request":"a" * 64,"role":"cohort_extractor","attempt":0,"status":"complete",
        "accounted":True,"usage_known":True,"usage":[{"input_tokens":12,"output_tokens":3}]}
    ledger = {"backend":"codex","model_calls":2,"total_tokens":15 + config.codex_unknown_usage_tokens,
        "cache_hits":0,"cost_usd":None,"attempts":[attempt,{
            "request":"b" * 64,"role":"generator","attempt":0,"status":"interrupted_unknown_usage",
            "accounted":True,"usage_known":False,"conservative_token_charge":config.codex_unknown_usage_tokens}]}
    published = {key:value for key,value in ledger.items() if key != "attempts"}
    published.update(input_tokens=12,output_tokens=3)
    if mutation == "call_count": ledger["model_calls"] = 1
    if mutation == "total_tokens": ledger["total_tokens"] += 1
    if mutation == "input_tokens": published["input_tokens"] += 1
    if mutation == "unaccounted": ledger["attempts"][0]["accounted"] = False
    if mutation == "pending": ledger["attempts"][0]["status"] = "started"
    if mutation == "unknown_charge": ledger["attempts"][1]["conservative_token_charge"] = 1
    write_json(tmp_path / "codex_usage.json",ledger)
    write_json(tmp_path / "agent_cache" / ("a" * 64 + ".json"),{"synthetic":True})
    if mutation is None:
        trial._verify_parent_codex_usage(tmp_path,config,published)
    else:
        with pytest.raises(ValueError):
            trial._verify_parent_codex_usage(tmp_path,config,published)


def test_cli_routes_explicit_continuation(tmp_path, monkeypatch, capsys):
    from finetune_data_lab import cli
    config_path = tmp_path / "config.yaml"
    config_path.write_text("qa_contract: image-claims-2\ncohort_policy: source_reported_bone_centered_tumor\nsources:\n  enabled: [pmc]\n  pmc_pairing_mode: single_case\n")
    task_path = tmp_path / "task.txt"; task_path.write_text(DESCRIPTION)
    received = {}
    def fake(audit, description, config, root, **kwargs):
        received.update(kwargs)
        return {"status":"partial"}
    monkeypatch.setattr(trial,"run_bone_trial",fake)
    assert cli.main(["run-bone-trial",str(tmp_path / "audit"),"--task-file",str(task_path),
        "--config",str(config_path),"--run-dir",str(tmp_path / "child"),
        "--continue-from",str(tmp_path / "parent"),"--resume"]) == 2
    assert received == {"continue_from":tmp_path / "parent", "resume":True}
    assert json.loads(capsys.readouterr().out)["status"] == "partial"


def test_fresh_execution_digest_is_live_and_legacy_digest_is_read_only_history():
    assert set(trial._implementation()) == set(trial.IMPLEMENTATION_FILES)
    assert trial._implementation()["bone_trial.py"] != trial.LEGACY_IMPLEMENTATION_SHA256["bone_trial.py"]
    trial._validate_implementation(trial.LEGACY_VERSION,trial.LEGACY_IMPLEMENTATION_SHA256)
    wrong = copy.deepcopy(trial.LEGACY_IMPLEMENTATION_SHA256); wrong["bone_trial.py"] = "f" * 64
    with pytest.raises(ValueError,match="identity"):
        trial._validate_implementation(trial.LEGACY_VERSION,wrong)
