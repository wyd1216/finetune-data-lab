"""Synthetic boundary checks; real TRL/LF acceptance is a separate execution."""
import copy
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from finetune_data_lab import uls_voi_framework as framework

QUESTION = "Locate the source-defined lesion in this clearly synthetic fixture."


def lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(root):
    return {p.relative_to(root).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


def fixture(tmp_path):
    trial = tmp_path / "formal-evaluation"
    trial.mkdir()
    accepted, trl, factory = [], [], []
    for index in range(2):
        relative = f"images/PRIVATE-SOURCE-{index}.png"
        image_path = trial / relative
        image_path.parent.mkdir(exist_ok=True)
        image = Image.new("RGB", (7, 5))
        image.putdata([(x * 20 + index, y * 30, x + y) for y in range(5) for x in range(7)])
        image.save(image_path)
        mask_relative = f"reference_masks/PRIVATE-MASK-{index}.png"
        mask_path = trial / mask_relative
        mask_path.parent.mkdir(exist_ok=True)
        mask = Image.new("L", (7, 5))
        ImageDraw.Draw(mask).rectangle((1, 1, 5, 3), fill=1)
        mask.save(mask_path)
        sample = {"id": f"PRIVATE-PATIENT-{index}", "split": "development_evaluation_only",
            "training_eligible": False, "images": [relative], "image_sha256": sha(image_path),
            "qa": {"question": QUESTION, "answer": "[142,200,858,800]"},
            "reference": {"reference_mask": mask_relative, "mask_sha256": sha(mask_path),
                "pixel_bbox": [1, 1, 6, 4], "normalized_bbox": [142, 200, 858, 800],
                "source_lesion_id": "PRIVATE-LESION", "source_patient_id": "PRIVATE-PATIENT",
                "source_k_index": 9, "segmented_pixels": 15}}
        accepted.append(sample)
        trl.append({"prompt": [{"role": "user", "content": [{"type": "image"},
            {"type": "text", "text": QUESTION}]}], "completion": [{"role": "assistant",
            "content": [{"type": "text", "text": sample["qa"]["answer"]}]}], "images": sample["images"]})
        factory.append({"conversations": [{"from": "human", "value": "<image>" + QUESTION},
            {"from": "gpt", "value": sample["qa"]["answer"]}], "images": sample["images"]})
    lines(trial / "accepted.jsonl", accepted)
    lines(trial / "trl/eval.jsonl", trl)
    lines(trial / "llamafactory/eval.jsonl", factory)
    return trial


def change_answer(trial, value):
    accepted, trl, factory = (rows(trial / name) for name in
        ("accepted.jsonl", "trl/eval.jsonl", "llamafactory/eval.jsonl"))
    answer = json.dumps(value)
    accepted[0]["qa"]["answer"] = answer
    trl[0]["completion"][0]["content"][0]["text"] = answer
    factory[0]["conversations"][1]["value"] = answer
    for name, value in (("accepted.jsonl", accepted), ("trl/eval.jsonl", trl),
                        ("llamafactory/eval.jsonl", factory)):
        lines(trial / name, value)


def test_eval_only_adapter_becomes_an_isolated_neutral_temporary_view(tmp_path):
    trial = fixture(tmp_path)
    before = snapshot(trial)
    scratch = tmp_path / "scratch"
    cases = framework._view(trial, scratch, question=QUESTION)
    assert len(cases) == 2
    assert cases[0]["geometry"]["normalized_bbox"] == [142, 200, 858, 800]
    assert cases[0]["geometry"]["source_bbox_in_processed_space"] == [128, 179.2, 768, 716.8]
    assert cases[0]["geometry"]["physical_units_required"] is False
    for adapter in ("trl", "llamafactory"):
        temporary = rows(scratch / adapter / "train.jsonl")
        assert [r["images"] for r in temporary] == [["images/input-0000.png"], ["images/input-0001.png"]]
        for forbidden in ("PRIVATE", "reference_masks", "mask_sha256", "source_k_index", "source_lesion"):
            assert forbidden not in (scratch / adapter / "train.jsonl").read_text()
        assert not (trial / adapter / "train.jsonl").exists()
    assert sha(scratch / "images/input-0000.png") == rows(trial / "accepted.jsonl")[0]["image_sha256"]
    assert not (scratch / "reference_masks").exists()
    assert snapshot(trial) == before


@pytest.mark.parametrize("adapter", ["trl", "llamafactory"])
@pytest.mark.parametrize("mutation", ["order", "answer", "image", "private_field", "missing_row", "extra_row"])
def test_incomplete_reordered_or_tainted_adapter_is_rejected_before_copy(tmp_path, adapter, mutation):
    trial = fixture(tmp_path)
    data = rows(trial / adapter / "eval.jsonl")
    if mutation == "order":
        data.reverse()
    elif mutation == "answer":
        if adapter == "trl":
            data[0]["completion"][0]["content"][0]["text"] = "[0,0,1000,1000]"
        else:
            data[0]["conversations"][1]["value"] = "[0,0,1000,1000]"
    elif mutation == "image":
        data[0]["images"] = data[1]["images"]
    elif mutation == "private_field":
        data[0]["reference_mask"] = "PRIVATE-MASK"
    elif mutation == "missing_row":
        data.pop()
    else:
        data.append(copy.deepcopy(data[0]))
    lines(trial / adapter / "eval.jsonl", data)
    before = snapshot(trial)
    with pytest.raises(ValueError, match="adapter"):
        framework._view(trial, tmp_path / "scratch", question=QUESTION)
    assert not (tmp_path / "scratch").exists()
    assert snapshot(trial) == before


@pytest.mark.parametrize("answer", [[143, 200, 857, 800], [142.0, 200, 858, 800],
    [True, 200, 858, 800], [142, 200, 858], [142, 200, 858, 800, 2], {"xmin": 142}])
def test_outward_quantization_and_integer_answer_boundary(tmp_path, answer):
    trial = fixture(tmp_path)
    change_answer(trial, answer)
    with pytest.raises(ValueError, match="quantization"):
        framework._view(trial, tmp_path / "scratch", question=QUESTION)


@pytest.mark.parametrize("box", [[1, 1, 1, 4], [-1, 1, 6, 4], [1, 1, 8, 4],
                                  [True, 1, 6, 4], [1.0, 1, 6, 4], [0, 0, 7, 5]])
def test_bbox_must_match_nonzero_mask_outer_edges(tmp_path, box):
    trial = fixture(tmp_path)
    data = rows(trial / "accepted.jsonl")
    data[0]["reference"]["pixel_bbox"] = box
    lines(trial / "accepted.jsonl", data)
    with pytest.raises(ValueError, match="outer-edge"):
        framework._view(trial, tmp_path / "scratch", question=QUESTION)


@pytest.mark.parametrize("mutation", ["missing_qa", "clinical_question", "train", "mask_as_input",
    "duplicate_id", "duplicate_image", "image_bytes", "mask_bytes", "empty_mask", "nonbinary_mask", "mask_size"])
def test_sidecar_or_evidence_errors_do_not_turn_into_loader_inputs(tmp_path, mutation):
    trial = fixture(tmp_path)
    accepted = rows(trial / "accepted.jsonl")
    if mutation == "missing_qa":
        accepted[0]["question"] = QUESTION
        accepted[0]["answer"] = accepted[0].pop("qa")["answer"]
    elif mutation == "clinical_question":
        accepted[0]["qa"]["question"] = "PRIVATE-PATIENT diagnosed malignancy"
    elif mutation == "train":
        accepted[0]["training_eligible"] = True
    elif mutation == "mask_as_input":
        accepted[0]["images"] = [accepted[0]["reference"]["reference_mask"]]
    elif mutation == "duplicate_id":
        accepted[1]["id"] = accepted[0]["id"]
    elif mutation == "duplicate_image":
        accepted[1]["images"] = accepted[0]["images"]
    elif mutation == "image_bytes":
        (trial / accepted[0]["images"][0]).write_bytes(b"changed original")
    elif mutation == "mask_bytes":
        (trial / accepted[0]["reference"]["reference_mask"]).write_bytes(b"changed reference")
    else:
        mask_path = trial / accepted[0]["reference"]["reference_mask"]
        if mutation == "empty_mask":
            Image.new("L", (7, 5)).save(mask_path)
        elif mutation == "mask_size":
            Image.new("L", (3, 3), 1).save(mask_path)
        else:
            mask = Image.new("L", (7, 5))
            mask.putpixel((1, 1), 128)
            mask.save(mask_path)
        accepted[0]["reference"]["mask_sha256"] = sha(mask_path)
    lines(trial / "accepted.jsonl", accepted)
    with pytest.raises(ValueError):
        framework._view(trial, tmp_path / "scratch", question=QUESTION)
    assert not (tmp_path / "scratch").exists()


@pytest.mark.parametrize("kind", ["symlink_image", "parent_path", "absolute_path", "symlink_mask"])
def test_input_file_aliases_or_escape_are_rejected(tmp_path, kind):
    trial = fixture(tmp_path)
    if kind == "symlink_mask":
        rel = rows(trial / "accepted.jsonl")[0]["reference"]["reference_mask"]
    else:
        rel = rows(trial / "accepted.jsonl")[0]["images"][0]
    path = trial / rel
    if kind.startswith("symlink"):
        other = tmp_path / "outside.png"
        other.write_bytes(path.read_bytes())
        path.unlink()
        path.symlink_to(other)
        with pytest.raises(ValueError, match="contained"):
            framework._view(trial, tmp_path / "scratch", question=QUESTION)
    else:
        with pytest.raises(ValueError, match="Unsafe"):
            framework._contained(trial, "../outside.png" if kind == "parent_path" else str(path))


@pytest.mark.parametrize("input_name", ["source", "trial", "processor"])
def test_output_alias_or_nested_output_cannot_touch_evidence(tmp_path, input_name):
    roots = []
    for name in ("source", "trial", "processor"):
        root = tmp_path / name
        root.mkdir()
        (root / "immutable.txt").write_text(name)
        roots.append(root)
    before = {str(r): snapshot(r) for r in roots}
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path / input_name, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        framework._output_path(alias / "new", roots)
    with pytest.raises(ValueError, match="overlaps"):
        framework._output_path(tmp_path / input_name / "new", roots)
    assert {str(r): snapshot(r) for r in roots} == before


def test_output_existing_and_scratch_aliases_rejected(tmp_path):
    trial = fixture(tmp_path)
    with pytest.raises(ValueError, match="new directory"):
        framework._output_path(trial, [])
    with pytest.raises(ValueError, match="overlaps"):
        framework._view(trial, trial / "scratch", question=QUESTION)
    scratch = tmp_path / "scratch"
    scratch.symlink_to(trial, target_is_directory=True)
    with pytest.raises(ValueError, match="new directory"):
        framework._view(trial, scratch, question=QUESTION)


def test_venv_python_symlink_is_preserved_and_nonexecutables_rejected(tmp_path):
    executable = tmp_path / "venv/bin/python"
    executable.parent.mkdir(parents=True)
    executable.symlink_to(sys.executable)
    assert framework._python_executable(executable) == str(executable)
    assert Path(framework._python_executable(executable)).is_symlink()
    plain = tmp_path / "not-python"
    plain.write_text("synthetic")
    with pytest.raises(ValueError, match="executable"):
        framework._python_executable(plain)


@pytest.mark.parametrize("name", framework.IMPLEMENTATIONS)
def test_every_executed_project_module_is_pinned_independently(name):
    pins = {n: "a" * 64 for n in framework.IMPLEMENTATIONS}
    actual = {**pins, name: "b" * 64}
    with pytest.raises(ValueError, match="implementation bytes changed"):
        framework.validate_implementation_pins(pins, actual)
    assert "spine_trial_framework.py" not in pins


@pytest.mark.parametrize("mutation", ["missing", "extra", "invalid"])
def test_code_pin_inventory_cannot_be_reduced_or_extended(mutation):
    pins = {n: "a" * 64 for n in framework.IMPLEMENTATIONS}
    actual = copy.deepcopy(pins)
    if mutation == "missing":
        actual.pop("uls_voi_trial.py")
    elif mutation == "extra":
        actual["unexecuted.py"] = "a" * 64
    else:
        actual["uls_voi_framework.py"] = "invalid"
    with pytest.raises(ValueError, match="implementation bytes changed"):
        framework.validate_implementation_pins(pins, actual)


def test_worker_checks_code_before_accessing_evidence(tmp_path, monkeypatch):
    pins = {n: "a" * 64 for n in framework.IMPLEMENTATIONS}
    monkeypatch.setattr(framework, "_implementation_hashes", lambda: {**pins, "uls_voi_framework.py": "b" * 64})
    with pytest.raises(ValueError, match="implementation bytes changed"):
        framework._worker_inputs(tmp_path / "missing-source", tmp_path / "missing-trial",
                                 tmp_path / "missing-processor", {"code_files": pins})


@pytest.mark.parametrize("target", ["source", "trial", "processor"])
def test_worker_pins_actual_source_and_entire_trial_not_only_manifests(tmp_path, monkeypatch, target):
    from finetune_data_lab import framework_validation
    roots = {}
    for name in ("source", "trial", "processor"):
        root = tmp_path / name
        root.mkdir()
        (root / "manifest.json").write_text("synthetic manifest")
        (root / "pixel-or-config.bin").write_bytes(b"immutable bytes")
        roots[name] = root
    pins = {n: "a" * 64 for n in framework.IMPLEMENTATIONS}
    monkeypatch.setattr(framework, "_implementation_hashes", lambda: pins)
    monkeypatch.setattr(framework_validation, "_processor_hashes", framework._pins)
    receipt = {"code_files": pins, "source_files": framework._pins(roots["source"]),
        "trial_files": framework._pins(roots["trial"]), "processor_files": framework._pins(roots["processor"])}
    framework._worker_inputs(roots["source"], roots["trial"], roots["processor"], receipt)
    (roots[target] / "pixel-or-config.bin").write_bytes(b"changed while manifest stayed unchanged")
    with pytest.raises(ValueError, match="inputs changed"):
        framework._worker_inputs(roots["source"], roots["trial"], roots["processor"], receipt)


def valid_worker_result():
    receipt = {"code_files": {n: "a" * 64 for n in framework.IMPLEMENTATIONS},
               "processor_files": {"tokenizer.json": "b" * 64}, "accepted": 1}
    original = {"samples": 1, "images": 1, "batch_count": 1, "all_selected_rows_covered": True,
        "prompt_mask_verified": True, "answer_boundary_verified": True, "image_mask_verified": True,
        "padding_mask_verified": True, "no_truncation": True}
    result = {"version": framework.VERSION, "status": "passed", "framework": "trl",
        "code_files": receipt["code_files"], "processor_files": receipt["processor_files"],
        "worker_inputs_sha256": "c" * 64, "formal_training_rows_created": 0, "training_started": False,
        "model_weights_loaded": False, "multi_image_order_verified": True, "original": original,
        "negative_controls": {name: True for name in ("prompt_supervision_error_rejected", "truncation_rejected",
            "multi_image_order_error_rejected", "spatial_flip_rejected")}}
    return receipt, result


@pytest.mark.parametrize("mutation", ["receipt", "partial", "boolean_count", "missing_control", "truncation",
    "image_order", "prompt_loss", "model", "train_rows", "wrong_version", "processor"])
def test_partial_or_stale_worker_claim_is_not_accepted(mutation):
    receipt, result = valid_worker_result()
    framework._validate_worker_result(result, "trl", receipt, "c" * 64)
    if mutation == "receipt":
        result["worker_inputs_sha256"] = "d" * 64
    elif mutation == "partial":
        result["original"]["samples"] = 0
    elif mutation == "boolean_count":
        result["original"]["samples"] = True
    elif mutation == "missing_control":
        result["negative_controls"].pop("spatial_flip_rejected")
    elif mutation == "truncation":
        result["original"]["no_truncation"] = False
    elif mutation == "image_order":
        result["multi_image_order_verified"] = False
    elif mutation == "prompt_loss":
        result["original"]["prompt_mask_verified"] = False
    elif mutation == "model":
        result["model_weights_loaded"] = True
    elif mutation == "train_rows":
        result["formal_training_rows_created"] = 1
    elif mutation == "wrong_version":
        result["version"] = "spine-evaluation-framework-preprocessing-1"
    else:
        result["processor_files"] = {}
    with pytest.raises(ValueError, match="complete evaluation preprocessing"):
        framework._validate_worker_result(result, "trl", receipt, "c" * 64)


@pytest.mark.parametrize("batch_size,timeout", [(True,600), (0,600), (1.5,600),
    (2,True), (2,0), (2,float("nan")), (2,float("inf"))])
def test_invalid_resource_limits_fail_before_inputs_or_output_access(tmp_path,batch_size,timeout):
    output=tmp_path/"must-not-exist"
    with pytest.raises(ValueError,match="limits"):
        framework.validate_trial_frameworks(tmp_path/"missing-source",tmp_path/"missing-trial",
            tmp_path/"missing-processor",output,sys.executable,sys.executable,
            batch_size=batch_size,timeout=timeout)
    assert not output.exists()
