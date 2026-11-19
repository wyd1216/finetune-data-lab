"""Candidate-specific boundary tests; real framework runs are separate."""
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image, ImageDraw
import pytest

from finetune_data_lab import uls_voi_batch_framework as module

QUESTION = "Locate the source-defined lesion in this synthetic candidate image."


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in data))


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def fixture(tmp_path, count=5):
    package = tmp_path / "candidate-package"
    package.mkdir()
    accepted, trl, factory = [], [], []
    for index in range(count):
        relative = f"images/PRIVATE-LESION-{index}.png"
        path = package / relative
        path.parent.mkdir(exist_ok=True)
        image = Image.new("RGB", (7, 5))
        image.putdata([(x*20+index, y*30+index, x+y) for y in range(5) for x in range(7)])
        image.save(path)
        mask_name = f"reference_masks/PRIVATE-TARGET-{index}.png"
        mask_path = package / mask_name
        mask_path.parent.mkdir(exist_ok=True)
        mask = Image.new("L", (7, 5))
        ImageDraw.Draw(mask).rectangle((1, 1, 5, 3), fill=1)
        mask.save(mask_path)
        # Gaps intentionally represent rejected frozen candidate ranks.
        sample = {"id": f"sample-{index*2+1:03d}", "split": "train_candidate_only", "intended_split": "train",
            "training_eligible": False, "production_eligible": False, "images": [relative], "image_sha256": sha(path),
            "qa": {"question": QUESTION, "answer": "[142,200,858,800]"},
            "reference": {"reference_mask": mask_name, "mask_sha256": sha(mask_path),
                "pixel_bbox": [1, 1, 6, 4], "normalized_bbox": [142, 200, 858, 800],
                "source_lesion_id": "PRIVATE-SOURCE", "patient_id": None, "source_k_index": 9}}
        accepted.append(sample)
        trl.append({"prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTION}]}],
            "completion": [{"role": "assistant", "content": [{"type": "text", "text": sample["qa"]["answer"]}]}],
            "images": sample["images"]})
        factory.append({"conversations": [{"from": "human", "value": "<image>"+QUESTION},
            {"from": "gpt", "value": sample["qa"]["answer"]}], "images": sample["images"]})
    lines(package / "accepted.jsonl", accepted)
    lines(package / "trl/candidates.jsonl", trl)
    lines(package / "llamafactory/candidates.jsonl", factory)
    (package / "manifest.json").write_text(json.dumps({"purpose": "source_supervised_preprocessing_candidates", "intended_split": "train",
        "training_eligible": False}))
    return package


def test_candidate_only_view_retains_all_ordered_gapped_ids_without_private_inputs(tmp_path):
    package = fixture(tmp_path)
    before = module._pins(package)
    scratch = tmp_path / "view"
    cases = module._view(package, scratch, question=QUESTION)
    assert [c["sample_id"] for c in cases] == ["sample-001", "sample-003", "sample-005", "sample-007", "sample-009"]
    assert cases[0]["geometry"]["pixel_bbox"] == [1, 1, 6, 4]
    assert cases[0]["geometry"]["physical_units_required"] is False
    for name in ("trl", "llamafactory"):
        text = (scratch / name / "train.jsonl").read_text()
        assert all(value not in text for value in ("PRIVATE", "reference", "source_k_index", "patient", "sample-"))
        assert [r["images"] for r in rows(scratch / name / "train.jsonl")] == [[f"images/input-{i:04d}.png"] for i in range(5)]
        assert not (package / name / "train.jsonl").exists()
    assert not (scratch / "reference_masks").exists()
    assert module._pins(package) == before


@pytest.mark.parametrize("adapter", ["trl", "llamafactory"])
@pytest.mark.parametrize("mutation", ["drop", "reverse", "duplicate", "private", "mask_input", "answer"])
def test_candidate_adapter_missing_order_duplicate_or_leak_rejected_before_copy(tmp_path, adapter, mutation):
    package = fixture(tmp_path)
    data = rows(package / adapter / "candidates.jsonl")
    if mutation == "drop": data.pop()
    elif mutation == "reverse": data.reverse()
    elif mutation == "duplicate": data[2] = copy.deepcopy(data[1])
    elif mutation == "private": data[0]["reference"] = {"source_diagnosis": "PRIVATE"}
    elif mutation == "mask_input": data[0]["images"] = ["reference_masks/PRIVATE-TARGET-0.png"]
    elif adapter == "trl": data[0]["completion"][0]["content"][0]["text"] = "[0,0,1000,1000]"
    else: data[0]["conversations"][1]["value"] = "[0,0,1000,1000]"
    lines(package / adapter / "candidates.jsonl", data)
    with pytest.raises(ValueError, match="adapter"):
        module._view(package, tmp_path / "view", question=QUESTION)
    assert not (tmp_path / "view").exists()


@pytest.mark.parametrize("field,value", [("purpose", "evaluation_only"), ("purpose", "train"),
    ("intended_split", "test"), ("training_eligible", True)])
def test_wrong_package_purpose_or_promoted_eligibility_rejected(tmp_path, field, value):
    package = fixture(tmp_path)
    manifest = json.loads((package / "manifest.json").read_text())
    manifest[field] = value
    (package / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="eligibility"):
        module._view(package, tmp_path / "view", question=QUESTION)


@pytest.mark.parametrize("name", ["trl/train.jsonl", "llamafactory/eval.jsonl"])
def test_old_train_or_eval_adapter_cannot_be_smuggled_into_candidate_package(tmp_path, name):
    package = fixture(tmp_path)
    lines(package / name, [])
    with pytest.raises(ValueError, match="Formal train/eval"):
        module._view(package, tmp_path / "view", question=QUESTION)


@pytest.mark.parametrize("mutation", ["split", "intended_split", "eligibility", "duplicate_id", "duplicate_image",
    "qa_private", "question", "image_bytes", "mask_bytes", "box", "empty_mask", "nonbinary", "mask_size"])
def test_candidate_source_or_answer_sidecar_errors_do_not_become_loader_inputs(tmp_path, mutation):
    package = fixture(tmp_path)
    data = rows(package / "accepted.jsonl")
    sample = data[0]
    if mutation == "split": sample["split"] = "development_evaluation_only"
    elif mutation == "intended_split": sample["intended_split"] = "test"
    elif mutation == "eligibility": sample["training_eligible"] = True
    elif mutation == "duplicate_id": data[1]["id"] = sample["id"]
    elif mutation == "duplicate_image": data[1]["images"] = sample["images"]
    elif mutation == "qa_private": sample["qa"]["diagnosis"] = "PRIVATE"
    elif mutation == "question": sample["qa"]["question"] = "PRIVATE diagnosis"
    elif mutation == "image_bytes": (package / sample["images"][0]).write_bytes(b"changed")
    elif mutation == "mask_bytes": (package / sample["reference"]["reference_mask"]).write_bytes(b"changed")
    elif mutation == "box": sample["reference"]["pixel_bbox"] = [0,0,7,5]
    else:
        path = package / sample["reference"]["reference_mask"]
        image = Image.new("L", (3,3) if mutation == "mask_size" else (7,5))
        if mutation == "nonbinary": image.putpixel((1,1),128)
        image.save(path);sample["reference"]["mask_sha256"] = sha(path)
    lines(package / "accepted.jsonl", data)
    with pytest.raises(ValueError):
        module._view(package, tmp_path / "view", question=QUESTION)
    assert not (tmp_path / "view").exists()


def valid_result(count=5, size=3):
    ids = [f"sample-{i*2+1:03d}" for i in range(count)]
    code = {name: "a"*64 for name in module.IMPLEMENTATIONS}
    profile = {"full_image_resize_only": True, "crop": False, "padding": False, "pan_and_scan": False, "rotation": False}
    geometry = {identifier: {"image_sha256":"b"*64,"annotation_sha256":"c"*64,"pixel_bbox":[1,1,6,4]} for identifier in ids}
    batches = []
    tokens = []
    for index, identifier in enumerate(ids):
        # Deliberately variable answers: no constant token count is valid.
        tokens.append({"index":index,"sample_id":identifier,"prompt_tokens":10+index,
            "expected_answer_tokens":4+index,"actual_supervised_tokens":4+index,
            "answer_token_ids_sha256":"d"*64,"prompt_token_ids_sha256":"e"*64,"answer_supervision_verified":True})
    for start in range(0,count,size):
        stop = min(start+size,count)
        rows = [{"sample_id":identifier,**geometry[identifier],"maximum_absolute_pixel_error":1e-7,
            "independent_full_resize_pixels_verified":True,"quantization_verified":True,"outward_coverage":True} for identifier in ids[start:stop]]
        batches.append({"start":start,"stop":stop,"samples":stop-start,"images":stop-start,
            "pixel_values_shape":[stop-start,3,896,896],"adapter_rows_sha256":str(start)*64 if start else "f"*64,
            "supervised_tokens":sum(t["actual_supervised_tokens"] for t in tokens[start:stop]),
            "localization_geometry":{"status":"passed","samples":stop-start,"rows":rows,"profile":profile},
            **{flag:True for flag in module.FLAGS if flag!="all_selected_rows_covered"}})
    receipt = {"accepted":count,"batch_size":size,"ordered_sample_ids":ids,"code_files":code,"processor_files":{"tokenizer.json":"f"*64},
        "case_geometry":geometry,"adapter_batch_sha256": {"trl":[b["adapter_rows_sha256"] for b in batches]}}
    original = {"samples":count,"images":count,"batch_size":size,"batch_count":len(batches),"batches":batches,
        "supervised_tokens":sum(t["actual_supervised_tokens"] for t in tokens),"pixel_values_shapes":[b["pixel_values_shape"] for b in batches],
        "localization_geometry":{"status":"passed","samples":count,"profile":profile,"rows":[r for b in batches for r in b["localization_geometry"]["rows"]]},
        **{flag:True for flag in module.FLAGS}}
    result = {"version":module.VERSION,"status":"passed","purpose":module.PACKAGE_PURPOSE,"intended_split":"train","training_eligible":False,
        "framework":"trl","code_files":code,"processor_files":receipt["processor_files"],"worker_inputs_sha256":"a"*64,
        "formal_training_rows_created":0,"training_started":False,"model_weights_loaded":False,"multi_image_order_verified":True,
        "negative_controls":{key:True for key in module.CONTROLS},"original":original,"per_example_tokens":tokens,
        "original_split":module.SPLIT,"temporary_loader_split_name":"train","source_use_eligibility_determined":False,
        "metric_measurement_validated":False,"medical_accuracy":"not_established"}
    return result,receipt


@pytest.mark.parametrize("count,size", [(1,3),(5,3),(10,3),(6,3)])
def test_full_variable_token_batches_and_tail_validate_without_hardcoded19(count,size):
    result,receipt = valid_result(count,size)
    module._validate_worker_result(result,"trl",receipt,"a"*64)


@pytest.mark.parametrize("mutation", ["tail_missing","range_gap","overlap","duplicate_range","reorder_ids","duplicate_ids",
    "sample_total","token_total","row_token_total","batch_token_total","negative_control","purpose","eligibility",
    "wrong_code","stale_receipt","wrong_processor","adapter_digest","shape","crop","changed_pixel_bbox","nan_pixels"])
def test_stale_partial_or_reordered_worker_results_fail(mutation):
    result,receipt = valid_result()
    original = result["original"]
    if mutation == "tail_missing": original["batches"].pop()
    elif mutation == "range_gap": original["batches"][1]["start"] += 1
    elif mutation == "overlap": original["batches"][1]["start"] -= 1
    elif mutation == "duplicate_range": original["batches"][1] = copy.deepcopy(original["batches"][0])
    elif mutation == "reorder_ids": original["batches"][0]["localization_geometry"]["rows"].reverse()
    elif mutation == "duplicate_ids": original["batches"][0]["localization_geometry"]["rows"][1]["sample_id"] = receipt["ordered_sample_ids"][0]
    elif mutation == "sample_total": original["samples"] -= 1
    elif mutation == "token_total": original["supervised_tokens"] += 1
    elif mutation == "row_token_total": result["per_example_tokens"][0]["actual_supervised_tokens"] += 1
    elif mutation == "batch_token_total": original["batches"][0]["supervised_tokens"] += 1
    elif mutation == "negative_control": result["negative_controls"].pop(module.CONTROLS[0])
    elif mutation == "purpose": result["purpose"] = "evaluation_only"
    elif mutation == "eligibility": result["training_eligible"] = True
    elif mutation == "wrong_code": result["code_files"] = {"only":"a"*64}
    elif mutation == "stale_receipt": result["worker_inputs_sha256"] = "b"*64
    elif mutation == "wrong_processor": result["processor_files"] = {}
    elif mutation == "adapter_digest": original["batches"][0]["adapter_rows_sha256"] = "0"*64
    elif mutation == "shape": original["batches"][0]["pixel_values_shape"] = [3,3,224,224]
    elif mutation == "crop": original["localization_geometry"]["profile"]["crop"] = True
    elif mutation == "changed_pixel_bbox": original["batches"][0]["localization_geometry"]["rows"][0]["pixel_bbox"] = [0,0,7,5]
    elif mutation == "nan_pixels": original["batches"][0]["localization_geometry"]["rows"][0]["maximum_absolute_pixel_error"] = float("nan")
    with pytest.raises(ValueError):
        module._validate_worker_result(result,"trl",receipt,"a"*64)


class Vector:
    def __init__(self, values): self.values = values
    def tolist(self): return list(self.values)


def test_capture_uses_actual_variable_answer_labels_and_preserves_order():
    cases = [{"sample_id":"a"},{"sample_id":"b"},{"sample_id":"c"}]
    token_rows = []
    def checker(package, processor, limit, offset=0):
        expected = [([9,9],list(range(i+2))) for i in range(offset,offset+limit)]
        return {"labels":[Vector([-100,-100]+answer) for _,answer in expected]},expected,limit
    capture = module._capture_checker(checker,cases,token_rows)
    capture(None,None,2,offset=0);capture(None,None,1,offset=2)
    assert [r["sample_id"] for r in token_rows] == ["a","b","c"]
    assert [r["actual_supervised_tokens"] for r in token_rows] == [2,3,4]
    with pytest.raises(ValueError,match="omitted, repeated or reordered"):
        capture(None,None,1,offset=1)


@pytest.mark.parametrize("mutation", ["label","drop","empty"])
def test_capture_rejects_changed_or_missing_actual_supervision(mutation):
    def checker(package,processor,limit,**kwargs):
        answer = [] if mutation=="empty" else [1,2]
        labels = [] if mutation=="drop" else [Vector([-100,1,3] if mutation=="label" else [-100]+answer)]
        return {"labels":labels},[([9],answer)],1
    capture = module._capture_checker(checker,[{"sample_id":"a"}],[])
    with pytest.raises(ValueError): capture(None,None,1,offset=0)


@pytest.mark.parametrize("mutation", ["missing","changed","malformed","extra"])
def test_every_actual_module_pin_is_required(mutation):
    expected = {name:"a"*64 for name in module.IMPLEMENTATIONS};observed = expected.copy()
    if mutation=="missing": observed.pop(next(iter(observed)))
    elif mutation=="changed": observed[next(iter(observed))] = "b"*64
    elif mutation=="malformed": observed[next(iter(observed))] = "X"*64
    else: observed["unaccounted.py"] = "a"*64
    with pytest.raises(ValueError,match="implementation"):
        module.validate_implementation_pins(expected,observed)


@pytest.mark.parametrize("input_name", ["acquisition","candidates","split","benchmark","package","processor"])
def test_worker_rechecks_every_source_metadata_benchmark_package_processor(tmp_path,monkeypatch,input_name):
    from finetune_data_lab import framework_validation
    roots = []
    for name,is_dir in [("acquisition",True),("candidates",False),("split",False),("benchmark",False),("package",True),("processor",True)]:
        p = tmp_path/name
        if is_dir: p.mkdir();(p/"payload.txt").write_text(name)
        else: p.write_text(name)
        roots.append(p)
    code = {name:"a"*64 for name in module.IMPLEMENTATIONS}
    monkeypatch.setattr(module,"_implementation_hashes",lambda:code)
    monkeypatch.setattr(framework_validation,"_processor_hashes",lambda p:module._pins(p))
    development=tmp_path/"development-reference.txt";development.write_text("immutable development reference")
    receipt = {"code_files":code,"input_pins":module._input_pins(*roots[:5]),"processor_files":module._pins(roots[5]),
        "development_reference_files":{str(development):sha(development)}}
    module._worker_inputs(tuple(roots),receipt)
    position = ["acquisition","candidates","split","benchmark","package","processor"].index(input_name)
    path = roots[position]/"payload.txt" if roots[position].is_dir() else roots[position]
    path.write_text("changed after parent verification")
    with pytest.raises(ValueError,match="inputs changed"):
        module._worker_inputs(tuple(roots),receipt)


def test_venv_alias_is_preserved_and_output_cannot_overlap_input_or_alias(tmp_path):
    venv = tmp_path/"venv/bin/python";venv.parent.mkdir(parents=True);venv.symlink_to(sys.executable)
    assert module._python_executable(venv)==str(venv)
    evidence = tmp_path/"evidence";evidence.mkdir()
    alias = tmp_path/"alias";alias.symlink_to(evidence,target_is_directory=True)
    with pytest.raises(ValueError,match="symlink"):module._output_path(alias/"new",(evidence,))
    with pytest.raises(ValueError,match="overlaps"):module._output_path(evidence/"new",(evidence,))
    with pytest.raises(ValueError,match="aliases"):module._input_path(alias,True)


def test_worker_fixed_development_reference_is_a_separate_required_input(tmp_path,monkeypatch):
    from finetune_data_lab import framework_validation
    paths=[]
    for name,is_dir in [("acq",True),("candidates",False),("split",False),("benchmark",False),("package",True),("processor",True)]:
        p=tmp_path/name
        if is_dir:p.mkdir();(p/"input").write_text(name)
        else:p.write_text(name)
        paths.append(p)
    code={name:"a"*64 for name in module.IMPLEMENTATIONS}
    monkeypatch.setattr(module,"_implementation_hashes",lambda:code)
    monkeypatch.setattr(framework_validation,"_processor_hashes",lambda p:module._pins(p))
    development=tmp_path/"old-dev-source";development.write_text("immutable")
    receipt={"code_files":code,"input_pins":module._input_pins(*paths[:5]),"processor_files":module._pins(paths[5]),
        "development_reference_files":{str(development):sha(development)}}
    module._worker_inputs(tuple(paths),receipt)
    development.write_text("same acq data cannot conceal changed old development reference")
    with pytest.raises(ValueError,match="development reference"):
        module._worker_inputs(tuple(paths),receipt)


def test_empty_candidates_rejected_without_a_false_empty_framework_pass(tmp_path):
    package=fixture(tmp_path,0)
    with pytest.raises(ValueError,match="every unique"):
        module._view(package,tmp_path/"view",question=QUESTION)
    assert not (tmp_path/"view").exists()


def test_scratch_and_image_aliases_cannot_modify_or_escape_candidate_evidence(tmp_path):
    package=fixture(tmp_path)
    with pytest.raises(ValueError,match="overlaps"):
        module._view(package,package/"view",question=QUESTION)
    sample=rows(package/"accepted.jsonl")[0]
    image=package/sample["images"][0]
    outside=tmp_path/"outside.png";outside.write_bytes(image.read_bytes());image.unlink();image.symlink_to(outside)
    with pytest.raises(ValueError,match="contained"):
        module._view(package,tmp_path/"view",question=QUESTION)


@pytest.mark.parametrize("size,timeout", [(0,10),(True,10),(1,0),(1,float("nan")),(1,float("inf"))])
def test_invalid_limits_fail_before_framework_or_parent_import(size,timeout):
    with pytest.raises(ValueError,match="limits"):
        module.validate_batch_frameworks(*([None]*9),batch_size=size,timeout=timeout)


@pytest.mark.parametrize("mutation", [None,"input_during_worker","parent_after_workers"])
def test_parent_orchestration_binds_synthetic_worker_replies_and_preserves_candidates(tmp_path,monkeypatch,mutation):
    """Mock replies exercise orchestration only; this is not a real framework run."""
    from finetune_data_lab import uls_voi_batch as source
    from finetune_data_lab import framework_validation
    package=fixture(tmp_path)
    before=module._pins(package)
    acq=tmp_path/"acq";acq.mkdir();(acq/"frozen.json").write_text("original")
    metadata=[]
    for name in ("candidates.json","split.json","v8.json"):
        p=tmp_path/name;p.write_text("{}");metadata.append(p)
    processor=tmp_path/"processor";processor.mkdir();(processor/"config.json").write_text("{}")
    development=tmp_path/"development";development.mkdir();(development/"original").write_text("fixed")
    monkeypatch.setattr(source,"QUESTION",QUESTION)
    monkeypatch.setattr(source,"DEVELOPMENT_ROOT",development)
    monkeypatch.setattr(source,"DEVELOPMENT_PINS",{"original":sha(development/"original")})
    verifications=[]
    def parent_verify(*args):
        verifications.append(args)
        return {"status":"passed","accepted":5,"stable":not (mutation=="parent_after_workers" and len(verifications)>1)}
    monkeypatch.setattr(source,"verify_batch",parent_verify)
    code={name:"a"*64 for name in module.IMPLEMENTATIONS}
    monkeypatch.setattr(module,"_implementation_hashes",lambda:code)
    monkeypatch.setattr(framework_validation,"_processor_hashes",lambda p:module._pins(p))
    commands=[]
    def synthetic_reply(command,**kwargs):
        commands.append(command)
        receipt_path=Path(command[command.index("--receipt")+1])
        receipt=json.loads(receipt_path.read_text())
        name=command[command.index("--worker")+1]
        result,_=valid_result(5,3)
        result.update(framework=name,code_files=receipt["code_files"],processor_files=receipt["processor_files"],worker_inputs_sha256=sha(receipt_path))
        for batch,digest in zip(result["original"]["batches"],receipt["adapter_batch_sha256"][name],strict=True):
            batch["adapter_rows_sha256"]=digest
            for row in batch["localization_geometry"]["rows"]:
                row.update(receipt["case_geometry"][row["sample_id"]])
        result["original"]["localization_geometry"]["rows"]=[r for b in result["original"]["batches"] for r in b["localization_geometry"]["rows"]]
        # Different framework templates may create different valid token totals.
        if name=="llamafactory":
            for row in result["per_example_tokens"]:
                row["expected_answer_tokens"]+=1;row["actual_supervised_tokens"]+=1
            for batch in result["original"]["batches"]:
                batch["supervised_tokens"]+=batch["samples"]
            result["original"]["supervised_tokens"]+=5
        module._write(Path(command[command.index("--output")+1]),result)
        if mutation=="input_during_worker":(acq/"frozen.json").write_text("changed")
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(module.subprocess,"run",synthetic_reply)
    executable=tmp_path/"venv/bin/python";executable.parent.mkdir(parents=True);executable.symlink_to(sys.executable)
    output=tmp_path/"verification"
    if mutation:
        with pytest.raises(ValueError,match="inputs changed|mutated"):
            module.validate_batch_frameworks(acq,*metadata,package,processor,output,executable,executable)
        assert not (output/"report.json").exists()
    else:
        report=module.validate_batch_frameworks(acq,*metadata,package,processor,output,executable,executable)
        assert report["framework_verified_candidate_rows"]==5 and report["training_eligible"] is False
        assert report["formal_training_rows_created"]==0 and len(commands)==2
        assert report["frameworks"]["trl"]["original"]["supervised_tokens"]!=report["frameworks"]["llamafactory"]["original"]["supervised_tokens"]
        assert commands[0][0]==str(executable) and executable.is_symlink()
        assert json.loads((output/"worker-inputs.json").read_text())["ordered_sample_ids"]==[f"sample-{i*2+1:03d}" for i in range(5)]
    assert module._pins(package)==before
