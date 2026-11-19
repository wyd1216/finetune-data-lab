"""Synthetic source-positive protocol checks, never medical validation."""
import copy
import hashlib
import json

from PIL import Image
import pytest

from finetune_data_lab.ai import BudgetExceeded, ModelError
from finetune_data_lab import detection_evaluation as evaluation
from finetune_data_lab.codex_backend import CodexRunner, strict_schema
from finetune_data_lab.models import Settings
from finetune_data_lab.storage import digest, read_json, write_json

VALID = {"answer": '{"state":"localized","bbox":[125,100,500,500]}'}


class SyntheticRunner:
    def __init__(self, responses=None, tokens_per_call=20):
        self.responses = list(responses or [VALID]*3)
        self.calls, self.closed = 0, 0
        self.requests = []
        self.tokens_per_call = tokens_per_call
    @property
    def stats(self):
        return {"backend":"fixture","model_calls":self.calls,"total_tokens":self.calls*self.tokens_per_call}
    def structured(self, role, system, user, schema, images=None):
        self.calls += 1
        self.requests.append({"role":role,"system":system,"user":json.loads(user),"images":images})
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return schema.model_validate(copy.deepcopy(response),strict=True)
    def close(self):
        self.closed += 1


class SyntheticCodexLedgerRunner(CodexRunner):
    """Exercise actual key/cache/event evidence without invoking a CLI/model."""
    def __init__(self, config, run):
        self.settings,self.root,self.version=config,run,"synthetic-codex-no-live-calls"
        self.cache,self.ledger_path=run/"agent_cache",run/"codex_usage.json"
        self.ledger={"backend":"codex","model_calls":0,"total_tokens":0,"cache_hits":0,"cost_usd":None,"attempts":[]}
    def structured(self, role, system, user, schema, images=None):
        payload={"answer":'{"state":"localized","bbox":[600,600,800,800]}'}
        key=digest({"version":self.version,"role":role,"system":system,"user":user,
            "schema":schema.model_json_schema(),"images":[image.sha256 for image in images],
            "model":self.settings.codex_judge_model,"adapter":1})
        write_json(self.cache/f"{key}.json",payload)
        self.ledger["attempts"].append({"request":key,"role":role,"status":"complete","accounted":True,
            "usage":[{"input_tokens":5,"output_tokens":5}]})
        self.ledger["model_calls"] += 1
        self.ledger["total_tokens"] += 10
        write_json(self.ledger_path,self.ledger)
        return schema.model_validate(payload,strict=True)


def settings(**changes):
    return Settings(max_model_calls=6,max_total_tokens=150000,retries=0,codex_timeout_seconds=240,**changes)


def benchmark(tmp_path,monkeypatch):
    from finetune_data_lab import detection_benchmark
    root=tmp_path/"frozen-source-benchmark"
    root.mkdir()
    write_json(root/"manifest.json",{"purpose":"clearly_synthetic_fixture"})
    by_split={}
    for split,count in (("calibration",3),("holdout",8)):
        refs=[]
        for index in range(count):
            image=root/f"{split}-{index}.png"
            Image.new("RGB",(40,32),(index*20,30,50)).save(image)
            refs.append({"id":f"synthetic-{split}-{index}","source_id":f"source-{split}-{index}",
                "patient_group":f"fictional-patient-{split}-{index}","image":str(image),
                "image_sha256":hashlib.sha256(image.read_bytes()).hexdigest(),"width":40,"height":32,
                "reference_state":"present","reference_bbox":[125,100,500,500],
                "target_scope":"fictional_source_bonelesion_only","source_evidence":{"kind":"synthetic_polygon"},
                "split":split})
        by_split[split]=refs
    def load(parent,split="calibration"):
        assert parent == root
        if split not in by_split:
            raise ValueError("Unsupported frozen split")
        return copy.deepcopy(by_split[split])
    monkeypatch.setattr(detection_benchmark,"load_detection_references",load)
    return root,by_split


def snapshot(root):
    return {p.relative_to(root).as_posix():(p.read_bytes(),p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


def rehash_completion(root):
    value=read_json(root/"completion.json")
    value["artifacts"]=evaluation._inventory(root)
    write_json(root/"completion.json",value)


def recorded_run(tmp_path,monkeypatch):
    root,refs=benchmark(tmp_path,monkeypatch)
    output=tmp_path/"evaluation"
    monkeypatch.setattr(evaluation,"DetectionCodexRunner",SyntheticCodexLedgerRunner)
    report=evaluation.evaluate_detection(root,output,settings())
    return root,refs,output,report


def test_calibration_records_valid_no_target_and_abstain_without_reference_payload_leakage(tmp_path,monkeypatch):
    root,refs=benchmark(tmp_path,monkeypatch)
    frozen=snapshot(root)
    runner=SyntheticRunner([VALID,{"answer":'{"state":"no_target"}'},{"answer":'{"state":"abstain"}'}])
    output=tmp_path/"evaluation"
    report=evaluation.evaluate_detection(root,output,settings(),runner_factory=lambda *_:runner)
    assert report["status"]=="complete" and report["validation_mode"]=="fixture"
    assert report["selected_references"]==report["source_patient_groups"]==3
    assert report["metrics"]["prediction_state_counts"]=={"localized":1,"no_target":1,"abstain":1,"error":0,"invalid":0,"empty":0,"missing":0}
    assert report["metrics"]["presence_metrics"]["false_negative_count"]==1
    assert report["metrics"]["localization_metrics"]["mean_iou_all_present_references"]==pytest.approx(1/3)
    assert report["source_relative_specificity"] is None and report["absent_reference_count"]==0
    assert report["source_positive_only"] and report["medical_ground_truth_verified"] is False
    assert report["training_dataset_labels_independently_validated"] is False
    assert runner.calls==3 and runner.closed==1
    predictions=[json.loads(line) for line in (output/"predictions.jsonl").read_text().splitlines()]
    assert [row["scoring_state"] for row in predictions]==["localized","no_target","abstain"]
    assert all("raw_answer" in row for row in predictions)
    for request in runner.requests:
        assert request["role"]=="visual_judge" and request["user"]=={"question":evaluation.QUESTION}
        text=request["system"]+json.dumps(request["user"],ensure_ascii=False)
        assert all(ref["id"] not in text and ref["source_id"] not in text and ref["patient_group"] not in text for ref in refs["calibration"])
        assert "reference_bbox" not in text and "125" not in text and "500" not in text
        assert len(request["images"])==1
        assert "本任务不是质量评分" in request["system"] and "负面质量判断在此仅表示abstain" in request["system"]
        assert "绝不能映射no_target" in request["system"]
    assert snapshot(root)==frozen


@pytest.mark.parametrize("raw",[
    '[125,100,500,500]', '{"state":"no_target","bbox":null}', '{"state":"abstain","bbox":null}',
    '{"state":"localized","bbox":null}', '{"state":"localized","bbox":[-1,10,2000,500]}',
    '{"state":"localized","bbox":[125,100,125,500]}', '{"state":"localized","bbox":[true,100,500,500]}',
    '{"state":"localized","bbox":[125.0,100,500,500]}', '{"state":"no_target","reason":"invented"}',
    '{"state":"no_target","state":"abstain"}', '{"state":"localized","bbox":[NaN,100,500,500]}',
    'not JSON',
])
def test_postpayload_protocol_and_geometry_errors_stay_invalid_without_repair_calls(tmp_path,monkeypatch,raw):
    root,_=benchmark(tmp_path,monkeypatch)
    runner=SyntheticRunner([{"answer":raw},VALID,VALID])
    output=tmp_path/"evaluation"
    report=evaluation.evaluate_detection(root,output,settings(),runner_factory=lambda *_:runner)
    assert report["status"]=="complete" and runner.calls==3
    assert report["metrics"]["prediction_state_counts"]["invalid"]==1
    assert report["metrics"]["prediction_state_counts"]["error"]==0
    assert report["metrics"]["localization_metrics"]["mean_iou_all_present_references"]==pytest.approx(2/3)
    assert any(read_json(path)["parsed_response"]=={"answer":raw} for path in (output/"responses").glob("*.json"))


def test_empty_text_is_empty_and_cannot_become_absence_or_abstention(tmp_path,monkeypatch):
    root,_=benchmark(tmp_path,monkeypatch)
    runner=SyntheticRunner([{"answer":" \n\t"},VALID,VALID])
    report=evaluation.evaluate_detection(root,tmp_path/"evaluation",settings(),runner_factory=lambda *_:runner)
    assert report["metrics"]["prediction_state_counts"]["empty"]==1
    assert report["metrics"]["prediction_state_counts"]["no_target"]==report["metrics"]["prediction_state_counts"]["abstain"]==0
    assert runner.calls==3


def test_conditional_json_semantics_allow_whitespace_and_key_order_only():
    result=evaluation._prediction("a",{"answer":' { "bbox": [125,100,500,500], "state": "localized" } '})
    assert result["state"]=="localized" and result["answer"]=="[125,100,500,500]"
    assert result["raw_answer"].startswith(" ")
    schema=strict_schema(evaluation.DetectionResponse.model_json_schema())
    assert schema["type"]=="object" and schema["required"]==["answer"] and schema["additionalProperties"] is False
    assert schema["properties"]["answer"]["type"]=="string" and "anyOf" not in schema


def test_transport_or_backend_failure_is_error_without_retries_or_secret_echo(tmp_path,monkeypatch):
    root,_=benchmark(tmp_path,monkeypatch)
    runner=SyntheticRunner([ModelError("SECRET must not leak"),{"answer":VALID["answer"],"bbox":None},VALID])
    report=evaluation.evaluate_detection(root,tmp_path/"evaluation",settings(),runner_factory=lambda *_:runner)
    assert report["status"]=="partial" and runner.calls==3
    assert report["metrics"]["prediction_state_counts"]["error"]==2
    assert report["metrics"]["prediction_state_counts"]["abstain"]==0
    assert "SECRET" not in json.dumps(report)


@pytest.mark.parametrize("budget",["calls","tokens"])
def test_budget_stop_keeps_all_frozen_references_and_reports_missing(tmp_path,monkeypatch,budget):
    root,_=benchmark(tmp_path,monkeypatch)
    config=settings()
    if budget=="calls":
        config.max_model_calls=1
    else:
        config.max_total_tokens=20
    runner=SyntheticRunner()
    report=evaluation.evaluate_detection(root,tmp_path/"evaluation",config,runner_factory=lambda *_:runner)
    assert report["status"]=="partial" and report["stop_reason"]=="model_budget_exhausted"
    assert runner.calls==1 and report["metrics"]["reference_count"]==3
    assert report["metrics"]["prediction_state_counts"]["missing"]==2
    assert report["metrics"]["localization_metrics"]["mean_iou_all_present_references"]==pytest.approx(1/3)


def test_holdout_requires_explicit_split_and_uses_all_eight_with_identical_prompt(tmp_path,monkeypatch):
    root,refs=benchmark(tmp_path,monkeypatch)
    config=settings(); config.max_model_calls=8
    runner=SyntheticRunner([VALID]*8)
    report=evaluation.evaluate_detection(root,tmp_path/"holdout",config,split="holdout",runner_factory=lambda *_:runner)
    assert report["selected_reference_ids"]==[ref["id"] for ref in refs["holdout"]]
    assert report["selected_references"]==report["source_patient_groups"]==runner.calls==8
    assert all(request["system"]==evaluation.SYSTEM and request["user"]=={"question":evaluation.QUESTION} for request in runner.requests)


def test_controls_are_not_model_results_or_clinical_pass_rules(tmp_path,monkeypatch):
    root,_=benchmark(tmp_path,monkeypatch)
    report=evaluation.evaluate_detection(root,tmp_path/"evaluation",settings(),runner_factory=lambda *_:SyntheticRunner())
    controls=report["baselines"]
    assert controls["oracle_reference_replay"]["metrics"]["localization_metrics"]["mean_iou_all_present_references"]==1
    assert controls["whole_image"]["metrics"]["rows"][0]["reference_area_coverage"]==1
    assert controls["whole_image"]["metrics"]["localization_metrics"]["mean_iou_all_present_references"]<.2
    assert controls["all_no_target"]["metrics"]["presence_metrics"]["false_negative_count"]==3
    assert controls["all_abstain"]["metrics"]["presence_metrics"]["decision_count"]==0
    assert controls["malformed_legacy_array"]["metrics"]["prediction_state_counts"]["invalid"]==3
    assert all(value["clinical_quality_threshold"] is False for value in controls.values())


def test_completed_resume_is_readonly_and_does_not_initialize_a_runner(tmp_path,monkeypatch):
    root,_=benchmark(tmp_path,monkeypatch)
    output=tmp_path/"evaluation"
    runner=SyntheticRunner()
    report=evaluation.evaluate_detection(root,output,settings(),runner_factory=lambda *_:runner)
    before=snapshot(output)
    def forbidden(*_):
        pytest.fail("Completed resume initialized inference")
    assert evaluation.evaluate_detection(root,output,settings(),resume=True,runner_factory=forbidden)==report
    assert snapshot(output)==before and runner.calls==3


@pytest.mark.parametrize("change",["split","budget","contract"])
def test_resume_cannot_change_frozen_selection_budget_or_implementation(tmp_path,monkeypatch,change):
    root,_=benchmark(tmp_path,monkeypatch)
    output=tmp_path/"evaluation"
    evaluation.evaluate_detection(root,output,settings(),runner_factory=lambda *_:SyntheticRunner())
    split,config="calibration",settings()
    if change=="split":
        split="holdout"
    elif change=="budget":
        config.max_model_calls=7
    else:
        original=evaluation.evaluation_contract
        monkeypatch.setattr(evaluation,"evaluation_contract",lambda:original()|{"version":"changed"})
    with pytest.raises(ValueError,match="identical benchmark"):
        evaluation.evaluate_detection(root,output,config,split=split,resume=True,
            runner_factory=lambda *_:pytest.fail("Changed resume initialized inference"))


def test_unknown_interrupted_dispatch_is_never_repurchased(tmp_path,monkeypatch):
    root,_=benchmark(tmp_path,monkeypatch)
    output=tmp_path/"evaluation"
    runner=SyntheticRunner([RuntimeError("synthetic interruption"),VALID,VALID])
    with pytest.raises(RuntimeError):
        evaluation.evaluate_detection(root,output,settings(),runner_factory=lambda *_:runner)
    assert runner.calls==1
    report=evaluation.evaluate_detection(root,output,settings(),resume=True,runner_factory=lambda *_:runner)
    assert runner.calls==3 and report["unknown_dispatches_not_repurchased"]==1
    assert report["metrics"]["prediction_state_counts"]["error"]==1


def test_response_written_before_state_commit_is_reused_without_another_attempt(tmp_path,monkeypatch):
    root,_=benchmark(tmp_path,monkeypatch)
    output=tmp_path/"evaluation"
    runner=SyntheticRunner()
    original=evaluation.write_json
    failed=False
    def crash(path,value):
        nonlocal failed
        if path.name=="state.json" and not failed and any(s["state"]=="complete" for s in value["slots"].values()):
            failed=True
            raise RuntimeError("synthetic state commit interruption")
        return original(path,value)
    monkeypatch.setattr(evaluation,"write_json",crash)
    with pytest.raises(RuntimeError):
        evaluation.evaluate_detection(root,output,settings(),runner_factory=lambda *_:runner)
    assert runner.calls==1 and len(list((output/"responses").glob("*.json")))==1
    report=evaluation.evaluate_detection(root,output,settings(),resume=True,runner_factory=lambda *_:runner)
    assert runner.calls==3 and report["unknown_dispatches_not_repurchased"]==0


def test_completed_backend_proofs_resume_without_model_and_cannot_downgrade_to_fixture(tmp_path,monkeypatch):
    root,_,output,report=recorded_run(tmp_path,monkeypatch)
    before=snapshot(output)
    monkeypatch.setattr(evaluation,"DetectionCodexRunner",lambda *_:pytest.fail("Completed backend resume initialized model"))
    assert evaluation.evaluate_detection(root,output,settings(),resume=True)==report
    assert snapshot(output)==before
    identity=read_json(output/"model_provenance.json")
    identity["validation_mode"]="fixture"
    for model in identity["model_provenance"].values():
        model.update(backend="fixture",model_resolution="fixture")
    write_json(output/"model_provenance.json",identity)
    rehash_completion(output)
    with pytest.raises(ValueError,match="downgraded to fixture"):
        evaluation.evaluate_detection(root,output,settings(),resume=True)


def test_resigned_response_cannot_contradict_original_backend_cache_or_finished_events(tmp_path,monkeypatch):
    root,refs,output,_=recorded_run(tmp_path,monkeypatch)
    reference=refs["calibration"][0]
    path=evaluation._response_path(output,reference)
    receipt=read_json(path)
    receipt["parsed_response"]=VALID
    receipt["response_sha256"]=digest(VALID)
    write_json(path,receipt)
    state=read_json(output/"state.json")
    state["slots"][reference["id"]].update(prediction=evaluation._prediction(reference["id"],VALID),response_sha256=digest(VALID))
    write_json(output/"state.json",state)
    rehash_completion(output)
    with pytest.raises(ValueError,match="actual Codex cache"):
        evaluation.evaluate_detection(root,output,settings(),resume=True)


@pytest.mark.parametrize("change",["missing_response","response_hash","usage","events"])
def test_resigned_completed_artifacts_cannot_hide_missing_response_or_changed_usage(tmp_path,monkeypatch,change):
    root,_,output,_=recorded_run(tmp_path,monkeypatch)
    if change=="missing_response":
        next((output/"responses").glob("*.json")).unlink()
    elif change=="response_hash":
        state=read_json(output/"state.json")
        next(iter(state["slots"].values()))["response_sha256"]="0"*64
        write_json(output/"state.json",state)
    elif change=="usage":
        state=read_json(output/"state.json"); state["model_usage"]["model_calls"]=0
        write_json(output/"state.json",state)
    else:
        events=[json.loads(line) for line in (output/"inference_events.jsonl").read_text().splitlines()]
        events[0]["request_sha256"]="0"*64
        (output/"inference_events.jsonl").write_text("".join(json.dumps(e)+"\n" for e in events))
    rehash_completion(output)
    with pytest.raises(ValueError):
        evaluation.evaluate_detection(root,output,settings(),resume=True)


def test_retries_and_resume_origin_are_rejected_before_inference(tmp_path,monkeypatch):
    root,_=benchmark(tmp_path,monkeypatch)
    config=settings(); config.retries=1
    with pytest.raises(ValueError,match="retries=0"):
        evaluation.evaluate_detection(root,tmp_path/"bad",config,runner_factory=lambda *_:pytest.fail("unexpected model"))
    with pytest.raises(ValueError,match="existing invocation"):
        evaluation.evaluate_detection(root,tmp_path/"orphan",settings(),resume=True,runner_factory=lambda *_:pytest.fail("unexpected model"))
    with pytest.raises(ValueError,match="isolated"):
        evaluation.evaluate_detection(root,root/"inside",settings())


def test_nonpositive_reference_cannot_be_relabelled_before_billing(tmp_path,monkeypatch):
    from finetune_data_lab import detection_benchmark
    root,refs=benchmark(tmp_path,monkeypatch)
    refs["calibration"][0]["reference_state"]="absent"
    monkeypatch.setattr(detection_benchmark,"load_detection_references",lambda *a,**k:copy.deepcopy(refs["calibration"]))
    with pytest.raises(ValueError,match="source-positive"):
        evaluation.evaluate_detection(root,tmp_path/"evaluation",settings(),runner_factory=lambda *_:pytest.fail("unexpected model"))


def test_new_codex_command_disables_instruction_docs_and_records_generic_command_policy(tmp_path):
    runner=object.__new__(evaluation.DetectionCodexRunner)
    runner.settings,runner.root=settings(),tmp_path
    directory=tmp_path/"agent-fictional"
    directory.mkdir()
    image=directory/"image-0.png"
    Image.new("RGB",(20,20),(20,30,40)).save(image)
    argv=runner._command(directory,directory/"schema.json",directory/"response.json","visual_judge",[image])
    assert argv[-1]=="-" and argv[1:3]==["exec","--strict-config"]
    assert "--ignore-user-config" in argv
    assert any(argv[i:i+2]==["-c","project_doc_max_bytes=0"] for i in range(len(argv)-1))
    assert ["--sandbox","read-only"]==argv[argv.index("--sandbox"):argv.index("--sandbox")+2]
    for feature in ("shell_tool","apps","plugins","multi_agent","browser_use","computer_use","image_generation","hooks"):
        assert ["--disable",feature] in [argv[i:i+2] for i in range(len(argv)-1)]
    evidence=json.loads((tmp_path/"command_evidence.jsonl").read_text())
    assert evidence["argv"]==argv and evidence["role"]=="visual_judge"
    assert evidence["image_sha256"]==[hashlib.sha256(image.read_bytes()).hexdigest()]
    assert "fictional-patient" not in json.dumps(evidence)
    legacy=object.__new__(CodexRunner)
    legacy.settings=settings()
    old=legacy._command(directory,directory/"schema.json",directory/"response.json","visual_judge",[image])
    assert "project_doc_max_bytes=0" not in old and "--strict-config" not in old


def test_configured_codex_uses_new_runner_and_injected_factory_keeps_its_path(tmp_path,monkeypatch):
    root,_=benchmark(tmp_path,monkeypatch)
    calls=[]
    def new_codex(config,run):
        calls.append("new_codex")
        return SyntheticCodexLedgerRunner(config,run)
    monkeypatch.setattr(evaluation,"DetectionCodexRunner",new_codex)
    monkeypatch.setattr("finetune_data_lab.pipeline.make_runner",lambda *_:pytest.fail("configured Codex used old factory"))
    assert evaluation.evaluate_detection(root,tmp_path/"configured",settings())["status"]=="complete"
    assert calls==["new_codex"]
    injected=SyntheticRunner()
    assert evaluation.evaluate_detection(root,tmp_path/"injected",settings(),runner_factory=lambda *_:injected)["status"]=="complete"
    assert calls==["new_codex"] and injected.calls==3


@pytest.mark.parametrize("reason",["model_error_or_invalid_structured_response","interrupted_unknown_consumption"])
def test_resigned_error_cannot_erase_a_successful_unchanged_backend_call(tmp_path,monkeypatch,reason):
    root,refs,output,_=recorded_run(tmp_path,monkeypatch)
    reference=refs["calibration"][0]
    evaluation._response_path(output,reference).unlink()
    state=read_json(output/"state.json")
    state["slots"][reference["id"]]["prediction"]={"id":reference["id"],"state":"error","error_reason":reason}
    write_json(output/"state.json",state)
    rehash_completion(output)
    with pytest.raises(ValueError,match="contradicts an original completed"):
        evaluation.evaluate_detection(root,output,settings(),resume=True)


def test_completed_backend_cache_recovers_a_crash_before_local_response_receipt_without_repurchase(tmp_path,monkeypatch):
    root,_=benchmark(tmp_path,monkeypatch)
    output=tmp_path/"evaluation"
    runner=SyntheticCodexLedgerRunner(settings(),output)
    original=evaluation.write_json
    failed=False
    def crash(path,value):
        nonlocal failed
        if path.parent.name=="responses" and not failed:
            failed=True
            raise RuntimeError("synthetic interruption before local response receipt")
        return original(path,value)
    monkeypatch.setattr(evaluation,"write_json",crash)
    with pytest.raises(RuntimeError):
        evaluation.evaluate_detection(root,output,settings(),runner_factory=lambda *_:runner)
    assert runner.stats["model_calls"]==1 and not list((output/"responses").glob("*.json"))
    report=evaluation.evaluate_detection(root,output,settings(),resume=True,runner_factory=lambda *_:runner)
    assert report["status"]=="complete" and runner.stats["model_calls"]==3
    assert report["unknown_dispatches_not_repurchased"]==0
