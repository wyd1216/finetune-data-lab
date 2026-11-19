"""Stopped synthetic collection reuse; no live source or model calls."""
import io
import json
from pathlib import Path

import httpx
from PIL import Image
import pytest

from finetune_data_lab.claim_quality import GenerationClaim
from finetune_data_lab.collection_state import implementation_fingerprint, build_receipt
from finetune_data_lab.demo import FixtureRunner
from finetune_data_lab.export import verify_export
from finetune_data_lab.models import TaskSpec
from finetune_data_lab.refinement import refine_collected_run
from finetune_data_lab.sources import SOURCE_POLICY_VERSION
from finetune_data_lab.storage import RunLock, digest, read_json, write_json
from test_collection_state import Service, collect, settings
from test_refinement import inventory


XML = b'''<article article-type="case-report" xmlns:xlink="http://www.w3.org/1999/xlink">
<front><article-meta><article-id pub-id-type="pmc">1</article-id><title-group>
<article-title>Synthetic case</article-title></title-group></article-meta></front>
<body><sec id="case"><title>Case presentation</title><p>A 30-year-old man presented with knee pain.</p>
<p>Radiographs showed a round lesion (<xref ref-type="fig" rid="F1">Figure 1</xref>).</p>
<p>Computed tomography showed the same lesion (<xref ref-type="fig" rid="F2">Figure 2</xref>).</p>
<fig id="F1"><caption><p>Radiograph shows a round lesion.</p></caption><graphic xlink:href="F1"/></fig>
<fig id="F2"><caption><p>Computed tomography shows a round lesion.</p></caption><graphic xlink:href="F2"/></fig>
</sec></body></article>'''


class NoQARunner(FixtureRunner):
    def structured(self, role, system, user, schema, images=None):
        self.calls += 1
        assert role == "generator" and schema is GenerationClaim
        return GenerationClaim(relevant=False, pairs=[])


def collected_parent(tmp_path):
    parent = tmp_path / "parent"
    cfg = settings(max_records=1, pmc_pairing_mode="single_case", pmc_required_modalities=["XR"])
    cfg.qa_contract = "image-claims-1"
    subject = TaskSpec(description="Synthetic fixed collection", modality="radiograph CT",
                       queries=["synthetic bone"], search_topics=["Synthetic lesion"],
                       language="English", target_count=2, include_terms=["shows"],
                       exclude_terms=["not a source phrase"])
    service = Service(["1"])

    def handler(request):
        path = request.url.path
        if path.endswith(".xml"):
            return httpx.Response(200, content=XML)
        if path.endswith("F2.png"):
            stream = io.BytesIO()
            Image.new("RGB", (8, 8), "red").save(stream, format="PNG")
            return httpx.Response(200, content=stream.getvalue())
        response = service(request)
        if path.endswith(".json"):
            value = response.json()
            value["media_urls"].append(value["media_urls"][0].replace("F1", "F2"))
            return httpx.Response(200, json=value)
        return response

    with RunLock(parent):
        records, issues = collect(parent / "sources", cfg, handler, subject)
        assert len(records) == 1 and not issues
        invocation = {"description": subject.description, "settings": cfg.model_dump(mode="json"),
                      "overrides": {"language": subject.language},
                      "source_policy_version": SOURCE_POLICY_VERSION,
                      "collection_contract": implementation_fingerprint()}
        write_json(parent / "invocation.json", invocation | {"fingerprint": digest(invocation)})
        write_json(parent / "task.json", subject.model_dump(mode="json"))
        serialized = [r.model_dump(mode="json") for r in records]
        write_json(parent / "collected.json", {"records": serialized, "sha256": digest(serialized)})
        write_json(parent / "source_issues.json", issues)
        # These intentionally invalid files must never be read or copied.
        for name in ("records.json", "decisions.jsonl", "agent_cache/old.json", "codex_usage.json"):
            path = parent / name
            path.parent.mkdir(exist_ok=True)
            path.write_text("old QA, model results and ledger are not new evidence")
    return parent, cfg, subject


def test_completed_collection_without_dataset_rebuilds_with_full_task_and_fresh_budget(tmp_path):
    parent, cfg, task = collected_parent(tmp_path)
    before = inventory(parent)
    runner = NoQARunner()
    child = tmp_path / "child"
    result = refine_collected_run(parent, cfg, child, target=1, runner=runner)
    assert result["status"] == "partial" and result["stop_reason"] == "fixed_source_pool_exhausted"
    assert runner.calls == 1  # No planner: the complete effective TaskSpec is retained.
    assert read_json(child / "task.json") == task.model_dump(mode="json") | {"target_count": 1}
    assert verify_export(child / "dataset")["valid"]
    assert inventory(parent) == before
    provenance = read_json(child / "invocation.json")["input_provenance"]
    assert provenance["mode"] == "fixed_collected_source_refinement"
    assert provenance["automatic_source_discovery"] is False
    assert provenance["new_source_download_bytes"] == 0
    assert provenance["parent_model_responses_reused"] is False
    assert provenance["parent_accepted_samples_reused"] is False
    assert provenance["parent_files_sha256"]["collected.json"] == before["collected.json"]
    assert "codex_usage.json" not in provenance["parent_files_sha256"]
    assert not (child / "agent_cache/old.json").exists()
    assert refine_collected_run(parent, cfg, child, target=1, runner=runner, resume=True) == result
    assert runner.calls == 1
    with pytest.raises(ValueError, match="Resume requires"):
        refine_collected_run(parent, cfg, child, target=2, runner=runner, resume=True)


@pytest.mark.parametrize("filename", ["collected.json", "source_issues.json", "task.json", "invocation.json",
                                    "sources/collection_receipt.json", "sources/pmc_collection_state.json"])
def test_missing_required_file_rejected_before_calls(tmp_path, filename):
    parent, cfg, _ = collected_parent(tmp_path)
    (parent / filename).unlink()
    runner = NoQARunner()
    with pytest.raises(ValueError):
        refine_collected_run(parent, cfg, tmp_path / "child", runner=runner)
    assert runner.calls == 0 and not (tmp_path / "child").exists()


@pytest.mark.parametrize("mutation", ["invocation", "description", "override", "task_queries", "collected", "issues",
                                     "receipt", "state", "ledger", "image", "xml", "original_path"])
def test_tampering_rejected_before_calls(tmp_path, mutation):
    parent, cfg, _ = collected_parent(tmp_path)
    if mutation in {"invocation", "description", "override"}:
        v = read_json(parent / "invocation.json")
        if mutation == "invocation":
            v["settings"]["retries"] += 1
        else:
            if mutation == "description": v["description"] = "changed task"
            else: v["overrides"]["language"] = "Chinese"
            v["fingerprint"] = digest({k: value for k, value in v.items() if k != "fingerprint"})
        write_json(parent / "invocation.json", v)
    elif mutation == "task_queries":
        v=read_json(parent / "task.json");v["queries"]=["changed query"]
        write_json(parent / "task.json",v)
    elif mutation == "collected":
        v=read_json(parent / "collected.json");v["records"][0]["evidence"]="changed source"
        v["sha256"]=digest(v["records"]);write_json(parent / "collected.json",v)
    elif mutation == "issues":
        write_json(parent / "source_issues.json", [{"source":"pmc","reason":"fabricated"}])
    elif mutation == "receipt":
        v=read_json(parent / "sources/collection_receipt.json");v["records_collected"]=0
        write_json(parent / "sources/collection_receipt.json",v)
    elif mutation in {"state", "ledger"}:
        v=read_json(parent / "sources/pmc_collection_state.json")
        if mutation == "state":
            v["downloaded_bytes"]+=1;write_json(parent / "sources/pmc_collection_state.json",v)
        else: write_json(Path(v["download_ledger_path"]),{"downloaded_bytes":0})
    else:
        row=read_json(parent / "collected.json")["records"][0]
        if mutation == "image": Path(row["images"][0]["path"]).write_bytes(b"changed pixels")
        elif mutation == "xml":
            (parent / "sources/documents" / (row["metadata"]["case_linkage"]["xml_sha256"]+".xml")).write_bytes(b"changed XML")
        else:
            v=read_json(parent / "collected.json")
            v["records"][0]["metadata"]["image_provenance"][0]["original_path"]="/outside/source.png"
            v["sha256"]=digest(v["records"]);write_json(parent / "collected.json",v)
    runner=NoQARunner()
    with pytest.raises(ValueError): refine_collected_run(parent,cfg,tmp_path / "child",runner=runner)
    assert runner.calls==0 and not (tmp_path / "child").exists()


def test_unfinished_collection_rejected_even_with_self_consistent_receipt(tmp_path):
    parent,cfg,_=collected_parent(tmp_path)
    path=parent / "sources/pmc_collection_state.json";state=read_json(path)
    state.update(status="interrupted",stop_reason=None)
    state["state_sha256"]=digest({k:v for k,v in state.items() if k!="state_sha256"})
    write_json(path,state);write_json(parent / "sources/collection_receipt.json",build_receipt(state))
    runner=NoQARunner()
    with pytest.raises(ValueError,match="has not stopped"):
        refine_collected_run(parent,cfg,tmp_path / "child",runner=runner)
    assert runner.calls==0


def test_active_parent_lock_and_nested_outputs_rejected(tmp_path):
    parent,cfg,_=collected_parent(tmp_path);runner=NoQARunner()
    with RunLock(parent):
        with pytest.raises(ValueError,match="already in use"):
            refine_collected_run(parent,cfg,tmp_path / "child",runner=runner)
    for output in (parent,parent / "child",tmp_path):
        with pytest.raises(ValueError,match="isolated"):
            refine_collected_run(parent,cfg,output,runner=runner)
    assert runner.calls==0


def test_parent_remains_locked_during_new_build(tmp_path,monkeypatch):
    parent,cfg,_=collected_parent(tmp_path)
    def fake_build(description,config,root,**kwargs):
        with pytest.raises(ValueError,match="already in use"):
            with RunLock(parent): pass
        rows,issues=kwargs["collector"](kwargs["fixed_task"],config,root / "sources")
        assert len(rows)==1 and not issues
        assert kwargs["fixed_task"].include_terms==["shows"]
        return {"status":"synthetic-only"}
    monkeypatch.setattr("finetune_data_lab.refinement.build",fake_build)
    assert refine_collected_run(parent,cfg,tmp_path / "child")["status"]=="synthetic-only"


def test_child_source_limit_and_bad_target_rejected_before_calls(tmp_path):
    parent,cfg,_=collected_parent(tmp_path);runner=NoQARunner()
    with pytest.raises(ValueError): refine_collected_run(parent,cfg,tmp_path / "child",target=0,runner=runner)
    assert runner.calls==0


def test_no_http_client_is_created_by_rebuild(tmp_path,monkeypatch):
    parent,cfg,_=collected_parent(tmp_path)
    monkeypatch.setattr("finetune_data_lab.sources.Fetcher",lambda *a,**k:pytest.fail("No network in fixed collection reuse"))
    assert refine_collected_run(parent,cfg,tmp_path / "child",runner=NoQARunner())["status"]=="partial"


@pytest.mark.parametrize("tamper", ["empty_records", "metadata", "image_path", "issues", "missing_issues"])
def test_child_resume_must_match_verified_parent_not_only_its_own_digest(tmp_path,tamper):
    parent,cfg,_=collected_parent(tmp_path);child=tmp_path / "child";runner=NoQARunner()
    def interrupted(*args,**kwargs):
        runner.calls+=1
        raise RuntimeError("Synthetic generation interruption")
    runner.structured=interrupted
    with pytest.raises(RuntimeError,match="interruption"):
        refine_collected_run(parent,cfg,child,runner=runner)
    checkpoint=read_json(child / "collected.json")
    if tamper=="empty_records": checkpoint["records"]=[]
    elif tamper=="metadata": checkpoint["records"][0]["metadata"]["unverified_source_change"]=True
    elif tamper=="image_path": checkpoint["records"][0]["images"][0]["path"]="changed.png"
    elif tamper=="issues": write_json(child / "source_issues.json",[{"reason":"fabricated"}])
    else: (child / "source_issues.json").unlink()
    checkpoint["sha256"]=digest(checkpoint["records"]);write_json(child / "collected.json",checkpoint)
    runner.structured=NoQARunner.structured.__get__(runner)
    with pytest.raises(ValueError,match="child collection checkpoint"):
        refine_collected_run(parent,cfg,child,runner=runner,resume=True)
    assert runner.calls==1 and not (child / "dataset").exists()


def test_unchanged_child_resume_restarts_only_unfinished_generation(tmp_path):
    parent,cfg,task=collected_parent(tmp_path);child=tmp_path / "child";runner=NoQARunner()
    def interrupted(*args,**kwargs):
        runner.calls+=1
        raise RuntimeError("Synthetic generation interruption")
    runner.structured=interrupted
    with pytest.raises(RuntimeError): refine_collected_run(parent,cfg,child,runner=runner)
    runner.structured=NoQARunner.structured.__get__(runner)
    assert refine_collected_run(parent,cfg,child,runner=runner,resume=True)["status"]=="partial"
    assert runner.calls==2 and read_json(child / "task.json")==task.model_dump(mode="json")


def test_parent_file_digest_change_invalidates_completed_child_resume(tmp_path):
    parent,cfg,_=collected_parent(tmp_path);child=tmp_path / "child";runner=NoQARunner()
    refine_collected_run(parent,cfg,child,runner=runner)
    ledger=Path(read_json(parent / "sources/pmc_collection_state.json")["download_ledger_path"])
    value=read_json(ledger);value["downloaded_bytes"]+=1;write_json(ledger,value)
    with pytest.raises(ValueError,match="Resume requires"):
        refine_collected_run(parent,cfg,child,runner=runner,resume=True)
    assert runner.calls==1


def test_rehashed_original_format_lie_rejected_before_calls(tmp_path):
    parent,cfg,_=collected_parent(tmp_path)
    checkpoint=read_json(parent / "collected.json")
    checkpoint["records"][0]["metadata"]["image_provenance"][0]["original_format"]="JPEG"
    checkpoint["sha256"]=digest(checkpoint["records"]);write_json(parent / "collected.json",checkpoint)
    state=read_json(parent / "sources/pmc_collection_state.json")
    state["records"]=checkpoint["records"]
    state["state_sha256"]=digest({k:v for k,v in state.items() if k!="state_sha256"})
    write_json(parent / "sources/pmc_collection_state.json",state)
    write_json(parent / "sources/collection_receipt.json",build_receipt(state))
    runner=NoQARunner()
    with pytest.raises(ValueError,match="format mismatch"):
        refine_collected_run(parent,cfg,tmp_path / "child",runner=runner)
    assert runner.calls==0


def test_fresh_child_with_prefilled_empty_collection_cannot_bypass_parent(tmp_path):
    parent,cfg,_=collected_parent(tmp_path);child=tmp_path / "child";runner=NoQARunner()
    write_json(child / "collected.json",{"records":[],"sha256":digest([])})
    write_json(child / "source_issues.json",[])
    assert not (child / "invocation.json").exists()
    with pytest.raises(ValueError,match="empty output directory"):
        refine_collected_run(parent,cfg,child,runner=runner,resume=False)
    assert runner.calls==0 and not (child / "invocation.json").exists()


@pytest.mark.parametrize("artifact",["decisions.jsonl","record_progress/old.json","agent_cache/old.json"])
def test_fresh_child_cannot_inherit_execution_artifacts_without_invocation(tmp_path,artifact):
    parent,cfg,_=collected_parent(tmp_path);child=tmp_path / "child";runner=NoQARunner()
    evidence_id=read_json(parent / "collected.json")["records"][0]["id"]
    path=child / artifact;path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"stage":"record_complete","evidence_id":evidence_id,"accepted":[],
                               "rejected":[{"reason":"old_run_cached_decision"}]})+'\n')
    with pytest.raises(ValueError,match="empty output directory"):
        refine_collected_run(parent,cfg,child,runner=runner)
    assert runner.calls==0 and not (child / "invocation.json").exists()


def test_existing_empty_child_is_supported(tmp_path):
    parent,cfg,_=collected_parent(tmp_path);child=tmp_path / "child";child.mkdir()
    runner=NoQARunner()
    assert refine_collected_run(parent,cfg,child,runner=runner)["status"]=="partial"
    assert runner.calls==1
