"""Synthetic point-aware framework contracts; real CPU acceptance is separate."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from PIL import Image, ImageDraw
import pytest

from finetune_data_lab import uls_voi_seeded_framework as module
from test_uls_voi_batch_framework import valid_result as old_result, Vector

QUESTION = "Synthetic given-target-point [502,502], return the complete tight box."


def lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def seed():
    return {"native_voxel_index": [128, 128, 64], "pixel_index_xy": [128, 128],
        "pixel_center_xy": [128.5, 128.5], "normalized_xy": [502, 502],
        "normalized_roundtrip_pixel_xy": [128, 128], "source_mask_foreground_verified": True,
        "selection": "project_deterministic_VOI_center_not_original_exact_click_field"}


def fixture(tmp_path, count=9):
    package = tmp_path / "seeded-package"; package.mkdir()
    accepted, trl, factory = [], [], []
    for i in range(count):
        image = package / f"images/case-{i:03d}.png"; image.parent.mkdir(exist_ok=True)
        values = bytes((x + 3*y + i) % 251 for y in range(256) for x in range(256))
        Image.frombytes("L", (256, 256), values).save(image)
        mask_path = package / f"reference_masks/mask-{i:03d}.png"; mask_path.parent.mkdir(exist_ok=True)
        mask = Image.new("L", (256, 256)); ImageDraw.Draw(mask).rectangle((120, 116, 139, 146), fill=1); mask.save(mask_path)
        sample = {"id": f"sample-{i*2+1:03d}", "images": [image.relative_to(package).as_posix()],
            "image_sha256": module._sha(image), "split": module.SPLIT, "intended_split": "train",
            "training_eligible": False, "production_eligible": False,
            "qa": {"question": QUESTION, "answer": "[468,453,547,575]"},
            "reference": {"reference_mask": mask_path.relative_to(package).as_posix(), "mask_sha256": module._sha(mask_path),
                "pixel_bbox": [120, 116, 140, 147], "normalized_bbox": [468, 453, 547, 575],
                "seed": seed(), "seed_space": "full_image_normalized_0_1000", "source_k_index": 64,
                "source_lesion_id": "PRIVATE-SOURCE", "patient_id": None}}
        accepted.append(sample)
        trl.append({"images": sample["images"], "prompt": [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": QUESTION}]}],
            "completion": [{"role": "assistant", "content": [{"type": "text", "text": sample["qa"]["answer"]}]}]})
        factory.append({"images": sample["images"], "conversations": [
            {"from": "human", "value": "<image>"+QUESTION}, {"from": "gpt", "value": sample["qa"]["answer"]}]})
    lines(package / "accepted.jsonl", accepted); lines(package / "trl/candidates.jsonl", trl)
    lines(package / "llamafactory/candidates.jsonl", factory)
    module._write(package / "manifest.json", {"purpose": module.PACKAGE_PURPOSE, "intended_split": "train", "training_eligible": False})
    return package


def test_point_roundtrip_nearest_center_and_full_resize_is_not_box_rounding(tmp_path):
    package = fixture(tmp_path, 1)
    cases, _ = module._candidate_rows(package, QUESTION)
    point = cases[0]["geometry"]["seed_geometry"]
    assert point["pixel_center_xy"] == [128.5, 128.5]
    assert point["normalized_xy"] == [502, 502] and point["normalized_roundtrip_pixel_xy"] == [128, 128]
    assert point["source_point_in_processed_space"] == [449.75, 449.75]
    assert point["normalized_point_in_processed_space"] == pytest.approx([449.792, 449.792])
    assert point["processed_point_error_pixels"] == pytest.approx([.042, .042])
    assert point["point_burned_into_image"] is False and not point["original_exact_source_click_claimed"]


def test_view_keeps_only_clean_image_question_seed_and_assistant_box(tmp_path):
    package = fixture(tmp_path); before = module._pins(package)
    cases = module._view(package, tmp_path / "view", question=QUESTION)
    assert len(cases) == 9 and cases[0]["seed_reference"] == seed()
    for framework in ("trl", "llamafactory"):
        text = (tmp_path / "view" / framework / "train.jsonl").read_text()
        assert text.count("[502,502]") == 9
        assert all(s not in text for s in ("PRIVATE", "native_voxel", "source_k", "reference", "sample-"))
    assert not (tmp_path / "view/reference_masks").exists()
    assert module._pins(package) == before


@pytest.mark.parametrize("field,value", [("normalized_xy", [500, 500]), ("normalized_xy", [501, 502]),
    ("native_voxel_index", [128, 128, 63]), ("pixel_index_xy", [127, 128]),
    ("pixel_center_xy", [128, 128]), ("normalized_roundtrip_pixel_xy", [129, 128]),
    ("source_mask_foreground_verified", False), ("selection", "original_author_exact_click")])
def test_wrong_point_index_plane_quantization_or_claim_rejected(tmp_path, field, value):
    package = fixture(tmp_path, 1); data = module._rows(package / "accepted.jsonl")
    data[0]["reference"]["seed"][field] = value; lines(package / "accepted.jsonl", data)
    with pytest.raises(ValueError): module._view(package, tmp_path / "view", question=QUESTION)
    assert not (tmp_path / "view").exists()


def test_false_on_target_boolean_does_not_override_actual_mask(tmp_path):
    package = fixture(tmp_path, 1); data = module._rows(package / "accepted.jsonl")
    mask_path = package / data[0]["reference"]["reference_mask"]
    mask = Image.open(mask_path); mask.putpixel((128, 128), 0); mask.save(mask_path)
    data[0]["reference"]["mask_sha256"] = module._sha(mask_path); lines(package / "accepted.jsonl", data)
    with pytest.raises(ValueError, match="outside.*target mask"):
        module._candidate_rows(package, QUESTION)


@pytest.mark.parametrize("framework", ["trl", "llamafactory"])
@pytest.mark.parametrize("mutation", ["wrong_point", "private", "reference_mask", "reorder"])
def test_adapter_seed_leakage_and_order_cannot_enter_loader(tmp_path, framework, mutation):
    package = fixture(tmp_path, 2); path = package / framework / "candidates.jsonl"; rows = module._rows(path)
    if mutation == "wrong_point":
        key = "prompt" if framework == "trl" else "conversations"
        if framework == "trl": rows[0][key][0]["content"][1]["text"] = QUESTION.replace("502", "501")
        else: rows[0][key][0]["value"] = "<image>" + QUESTION.replace("502", "501")
    elif mutation == "private": rows[0]["seed_reference"] = seed()
    elif mutation == "reference_mask": rows[0]["images"] = ["reference_masks/mask-000.png"]
    else: rows.reverse()
    lines(path, rows)
    with pytest.raises(ValueError): module._view(package, tmp_path / "view", question=QUESTION)


def valid_result(tmp_path, count=9, size=4):
    result, receipt = old_result(count, size)
    result["version"] = module.VERSION; result["code_files"] = {n: "a"*64 for n in module.IMPLEMENTATIONS}
    result["negative_controls"] = {n: True for n in module.CONTROLS}; receipt["code_files"] = result["code_files"]
    mask_path = tmp_path / "valid-mask.png"; image = Image.new("L", (256, 256)); image.putpixel((128, 128), 1); image.save(mask_path)
    point = module._point_geometry(seed(), mask_path, 256, 256, 64)
    for geometry in receipt["case_geometry"].values(): geometry["seed_geometry"] = point
    for batch in result["original"]["batches"]:
        for row in batch["localization_geometry"]["rows"]: row["seed_geometry"] = point
    for row in result["per_example_tokens"]: row.update(seed_prompt_verified=True, seed_normalized_xy=[502, 502])
    return result, receipt


def test_nine_rows_realistic_tail_and_variable_token_totals_are_required(tmp_path):
    result, receipt = valid_result(tmp_path)
    module._validate_worker_result(result, "trl", receipt, "a"*64)
    assert [b["samples"] for b in result["original"]["batches"]] == [4, 4, 1]


@pytest.mark.parametrize("mutation", ["tail", "seed", "prompt", "wrong_code", "version", "point_control", "order", "tokens", "flipped", "resize"])
def test_worker_reply_must_establish_seed_geometry_and_full_actual_preprocessing(tmp_path, mutation):
    result, receipt = valid_result(tmp_path)
    if mutation == "tail": result["original"]["batches"].pop()
    elif mutation == "seed": result["original"]["batches"][0]["localization_geometry"]["rows"][0]["seed_geometry"] = {}
    elif mutation == "prompt": result["per_example_tokens"][0]["seed_prompt_verified"] = False
    elif mutation == "wrong_code": result["code_files"] = {}
    elif mutation == "version": result["version"] = "uls-voi-candidate-batch-framework-preprocessing-1"
    elif mutation == "point_control": result["negative_controls"].pop("off_target_point_rejected")
    elif mutation == "order": result["original"]["batches"][0]["localization_geometry"]["rows"].reverse()
    elif mutation == "tokens": result["per_example_tokens"][0]["actual_supervised_tokens"] += 1
    elif mutation == "flipped": result["original"]["batches"][0]["localization_geometry"]["rows"][0]["maximum_absolute_pixel_error"] = 1
    else: result["original"]["batches"][0]["pixel_values_shape"] = [4,3,224,224]
    with pytest.raises(ValueError): module._validate_worker_result(result, "trl", receipt, "a"*64)


@pytest.mark.parametrize("point", ["[502,502]", "[501,502]", "no point", "[502,502][502,502]"])
def test_actual_prompt_tokens_must_contain_the_exact_single_seed(point):
    processor = SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda ids, **kw: point))
    def checker(package, processor, limit, **kwargs):
        return {"labels": [Vector([-100, 1, 2])]}, [([9], [1,2])], 1
    token_rows = []; capture = module._capture_checker(checker, [{"sample_id":"a"}], token_rows)
    if point == "[502,502]":
        capture(None, processor, 1, offset=0); assert token_rows[0]["seed_prompt_verified"] is True
    else:
        with pytest.raises(ValueError, match="prompt lost or changed"):
            capture(None, processor, 1, offset=0)


@pytest.mark.parametrize("which", range(7))
def test_child_rechecks_source_parent_seeded_metadata_and_processor(tmp_path, monkeypatch, which):
    from finetune_data_lab import framework_validation
    paths = []
    for name, directory in (("acq",True),("candidates",False),("split",False),("v8",False),("parent",True),("seeded",True),("processor",True)):
        p=tmp_path/name
        if directory: p.mkdir(); (p/"data").write_text(name)
        else: p.write_text(name)
        paths.append(p)
    code = {n: "a"*64 for n in module.IMPLEMENTATIONS}
    monkeypatch.setattr(module, "_implementation_hashes", lambda:code)
    monkeypatch.setattr(framework_validation, "_processor_hashes", module._pins)
    development=tmp_path/"dev"; development.write_text("original")
    receipt={"code_files":code,"input_pins":module._input_pins(*paths[:6]),"processor_files":module._pins(paths[6]),
        "development_reference_files":{str(development):module._sha(development)}}
    module._worker_inputs(tuple(paths),receipt)
    p=paths[which]/"data" if paths[which].is_dir() else paths[which]; p.write_text("changed")
    with pytest.raises(ValueError, match="inputs changed"): module._worker_inputs(tuple(paths),receipt)


def test_venv_paths_are_not_resolved_and_output_overlap_is_blocked(tmp_path):
    exe=tmp_path/"venv/bin/python";exe.parent.mkdir(parents=True);exe.symlink_to(sys.executable)
    assert module._python_executable(exe)==str(exe)
    source=tmp_path/"source";source.mkdir()
    with pytest.raises(ValueError): module._output_path(source/"child",(source,))


@pytest.mark.parametrize("size,timeout", [(0,1),(True,1),(1,0),(1,float("nan")),(1,float("inf"))])
def test_invalid_limits_do_not_start_parent_or_child(size,timeout):
    with pytest.raises(ValueError,match="limits"):
        module.validate_seeded_frameworks(*([None]*10),batch_size=size,timeout=timeout)


@pytest.mark.parametrize("mutation", [None,"parent_input","after_verification"])
def test_parent_dispatches_new_worker_and_reverifies_both_packages(tmp_path,monkeypatch,mutation):
    from finetune_data_lab import uls_voi_seeded as source, uls_voi_batch, framework_validation
    package=fixture(tmp_path);before=module._pins(package)
    acq=tmp_path/"acq";acq.mkdir();(acq/"data").write_text("source")
    parent=tmp_path/"parent";parent.mkdir();(parent/"data").write_text("old maximum-area")
    processor=tmp_path/"processor";processor.mkdir();(processor/"data").write_text("processor")
    metadata=[]
    for name in ("candidates","split","v8"):
        p=tmp_path/name;p.write_text("{}");metadata.append(p)
    development=tmp_path/"dev";development.mkdir();(development/"original").write_text("fixed")
    monkeypatch.setattr(uls_voi_batch,"DEVELOPMENT_ROOT",development)
    monkeypatch.setattr(uls_voi_batch,"DEVELOPMENT_PINS",{"original":module._sha(development/"original")})
    monkeypatch.setattr(source,"QUESTION",QUESTION)
    verifications=[]
    def parent_verify(*args):
        verifications.append(args)
        return {"status":"passed","accepted":9,"stable":not(mutation=="after_verification" and len(verifications)>1)}
    monkeypatch.setattr(source,"verify_seeded",parent_verify)
    code={n:"a"*64 for n in module.IMPLEMENTATIONS}
    monkeypatch.setattr(module,"_implementation_hashes",lambda:code)
    monkeypatch.setattr(framework_validation,"_processor_hashes",module._pins)
    commands=[]
    def reply(command,**kwargs):
        commands.append(command);receipt_path=Path(command[command.index("--receipt")+1]);receipt=json.loads(receipt_path.read_text())
        name=command[command.index("--worker")+1]
        result,_=valid_result(tmp_path)
        result.update(framework=name,code_files=code,processor_files=receipt["processor_files"],worker_inputs_sha256=module._sha(receipt_path))
        for batch,sha in zip(result["original"]["batches"],receipt["adapter_batch_sha256"][name],strict=True):
            batch["adapter_rows_sha256"]=sha
            for row in batch["localization_geometry"]["rows"]:row.update(receipt["case_geometry"][row["sample_id"]])
        result["original"]["localization_geometry"]["rows"]=[r for b in result["original"]["batches"] for r in b["localization_geometry"]["rows"]]
        module._write(Path(command[command.index("--output")+1]),result)
        if mutation=="parent_input":(parent/"data").write_text("changed")
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(module.subprocess,"run",reply)
    exe=tmp_path/"venv/bin/python";exe.parent.mkdir(parents=True);exe.symlink_to(sys.executable)
    output=tmp_path/"frameworks"
    if mutation:
        with pytest.raises(ValueError):module.validate_seeded_frameworks(acq,*metadata,parent,package,processor,output,exe,exe)
        assert not(output/"report.json").exists()
    else:
        report=module.validate_seeded_frameworks(acq,*metadata,parent,package,processor,output,exe,exe)
        assert report["accepted"]==9 and report["training_eligible"] is False
        assert len(commands)==2 and all("finetune_data_lab.uls_voi_seeded_framework" in c for c in commands)
        assert commands[0][0]==str(exe) and exe.is_symlink()
        assert len(verifications)==2 and all(args[-2:]==(parent,package) for args in verifications)
    assert module._pins(package)==before
