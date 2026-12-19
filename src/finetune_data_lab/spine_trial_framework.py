"""Model-free, evaluation-only CT adapter acceptance in real framework environments.

The public orchestrator verifies the source/reference/trial. Lightweight workers
only materialize verified eval adapters in temporary loader views; no model or
trainer is created and no formal train split is written to the published trial.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

VERSION = "spine-evaluation-framework-preprocessing-1"
IMPLEMENTATIONS = ("__init__.py", "spine_trial_framework.py", "spine_trial.py",
                   "spine_reference.py", "spine_geometry.py", "framework_validation.py",
                   "localization_framework.py")
CONTROLS = ("prompt_supervision_error_rejected", "truncation_rejected",
            "multi_image_order_error_rejected", "spatial_flip_rejected")
FLAGS = ("all_selected_rows_covered", "prompt_mask_verified", "answer_boundary_verified",
         "image_mask_verified", "padding_mask_verified", "no_truncation")


def _python_executable(value):
    # Resolving the final symlink loses pyvenv.cfg discovery and silently runs
    # the system interpreter. Preserve the explicitly selected venv executable.
    path = Path(os.path.abspath(value))
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError("Framework interpreter must be an executable file")
    return str(path)


def _input_path(value, directory):
    path = Path(value).absolute()
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("Framework input aliases are forbidden")
    if (directory and not path.is_dir()) or (not directory and not path.is_file()):
        raise ValueError("Framework input has wrong file/directory type")
    return path.resolve(strict=True)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _implementation_hashes():
    return {name: _sha(Path(__file__).with_name(name)) for name in IMPLEMENTATIONS}


def validate_implementation_pins(expected, observed):
    """Pure comparison of every implementation executed by a framework worker."""
    if (not isinstance(expected, dict) or not isinstance(observed, dict)
            or set(expected) != set(IMPLEMENTATIONS) or set(observed) != set(IMPLEMENTATIONS)
            or any(not isinstance(v, str) or re.fullmatch(r"[0-9a-f]{64}", v) is None
                   for v in (*expected.values(), *observed.values())) or expected != observed):
        raise ValueError("Framework implementation bytes changed")


def _worker_inputs(trial, processor_path, receipt, *, source=None, reference=None):
    from .framework_validation import _processor_hashes
    validate_implementation_pins(receipt["code_files"], _implementation_hashes())
    if source is not None or "source_files" in receipt:
        if source is None or _pins(source) != receipt.get("source_files"):
            raise ValueError("Worker inputs changed after parent validation")
    if reference is not None or "reference_files" in receipt:
        if reference is None or _pins(reference) != receipt.get("reference_files"):
            raise ValueError("Worker inputs changed after parent validation")
    if (_pins(trial) != receipt["trial_files"]
            or _processor_hashes(processor_path) != receipt["processor_files"]):
        raise ValueError("Worker inputs changed after parent validation")


def _output_path(output, inputs):
    """Reject aliases before any directory, receipt or log can be created."""
    output = Path(output).absolute()
    if any(path.is_symlink() for path in (output, *output.parents)):
        raise ValueError("Framework output path contains a symlink")
    output = output.resolve(strict=False)
    if output.exists():
        raise ValueError("Framework output must be a new directory")
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in inputs):
        raise ValueError("Framework output overlaps evidence or processor")
    return output


def _rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    allow_nan=False, indent=2) + "\n")


def _contained(root, relative):
    if (not isinstance(relative, str) or not relative or Path(relative).is_absolute()
            or ".." in Path(relative).parts):
        raise ValueError("Unsafe trial input path")
    path = root / relative
    if (not path.is_file() or any(p.is_symlink() for p in (path, *path.parents))
            or not path.resolve().is_relative_to(root.resolve())):
        raise ValueError("Trial input must be a contained regular file")
    return path


def _view(trial, scratch, *, question):
    """Verify adapter correspondence, then make a temporary loader-only train view."""
    from PIL import Image
    trial, scratch = Path(trial), Path(scratch)
    if scratch.exists() or scratch.is_symlink():
        raise ValueError("Temporary loader view must be a new directory")
    if (scratch.resolve().is_relative_to(trial.resolve())
            or trial.resolve().is_relative_to(scratch.resolve())
            or any(p.is_symlink() for p in scratch.parents)):
        raise ValueError("Temporary loader view overlaps trial or an alias")
    samples = _rows(trial / "accepted.jsonl")
    trl, factory = _rows(trial / "trl/eval.jsonl"), _rows(trial / "llamafactory/eval.jsonl")
    if (not samples or not len(samples) == len(trl) == len(factory)
            or any(not isinstance(s, dict) or not isinstance(s.get("id"), str) or not s["id"] for s in samples)
            or len({sample["id"] for sample in samples}) != len(samples)):
        raise ValueError("Only clean one-image evaluation examples are supported")
    cases, view_trl, view_factory, copies = [], [], [], []
    used_images = set()
    used_shas = set()
    for index, (sample, trow, frow) in enumerate(zip(samples, trl, factory, strict=True)):
        paths = sample.get("images")
        if (sample.get("split") != "development_evaluation_only" or sample.get("training_eligible") is not False
                or not isinstance(paths, list) or len(paths) != 1 or not isinstance(paths[0], str)
                or not paths[0].startswith("images/") or sample.get("question") != question
                or not isinstance(sample.get("answer"), str)):
            raise ValueError("Only clean one-image evaluation examples are supported")
        expected_t = {"prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": sample["question"]}]}],
                      "completion": [{"role": "assistant", "content": [{"type": "text", "text": sample["answer"]}]}],
                      "images": paths}
        expected_f = {"conversations": [{"from": "human", "value": "<image>" + sample["question"]},
                                        {"from": "gpt", "value": sample["answer"]}], "images": paths}
        if trow != expected_t or frow != expected_f:
            raise ValueError("Eval adapter order, image, question or answer differs")
        source = _contained(trial, paths[0])
        resolved_source = source.resolve()
        source_sha = _sha(source)
        if resolved_source in used_images or source_sha in used_shas:
            raise ValueError("Only clean one-image evaluation examples are supported")
        used_images.add(resolved_source)
        used_shas.add(source_sha)
        if not isinstance(sample.get("image_sha256"), str) or source_sha != sample["image_sha256"]:
            raise ValueError("Clean image bytes differ from accepted identity")
        with Image.open(source) as image:
            image.load()
            if image.format != "PNG" or image.getexif().get(274) not in (None, 1):
                raise ValueError("CT eval input must be an unrotated PNG")
            width, height = image.size
        reference = sample.get("reference_only")
        if not isinstance(reference, dict):
            raise ValueError("Missing reference sidecar")
        mask_name = reference.get("reference_mask")
        if not isinstance(mask_name, str) or not mask_name.startswith("reference_masks/"):
            raise ValueError("Reference mask must stay in the audit sidecar")
        mask_path = _contained(trial, mask_name)
        mask_sha = _sha(mask_path)
        if not isinstance(reference.get("mask_sha256"), str) or mask_sha != reference["mask_sha256"]:
            raise ValueError("Reference mask bytes changed")
        with Image.open(mask_path) as mask:
            mask.load()
            colors = mask.getcolors(maxcolors=3)
            values = {value for _, value in colors} if colors is not None else set()
            if (mask.format != "PNG" or mask.mode not in ("L", "1") or mask.size != (width, height)
                    or mask.getexif().get(274) not in (None, 1) or not values
                    or not (values <= {0, 1} or values <= {0, 255}) or mask.getbbox() is None):
                raise ValueError("Reference mask is not a paired nonempty binary PNG")
            mask_box = list(mask.getbbox())
        box = reference.get("pixel_bbox")
        if (not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box)
                or not 0 <= box[0] < box[2] <= width or not 0 <= box[1] < box[3] <= height
                or box != mask_box):
            raise ValueError("Invalid original CT mask edge box")
        dims = [width, height, width, height]
        normalized = [v * 1000 // d if i < 2 else (v * 1000 + d - 1) // d
                      for i, (v, d) in enumerate(zip(box, dims, strict=True))]
        try:
            answer = json.loads(sample["answer"])
        except (TypeError, ValueError):
            raise ValueError("Invalid outward edge quantization answer") from None
        if (not isinstance(answer, list) or len(answer) != 4 or any(type(v) is not int for v in answer)
                or answer != normalized or reference.get("normalized_bbox") != normalized):
            raise ValueError("CT eval answer changed outward edge quantization")
        geometry = {"original_size": {"width": width, "height": height}, "processed_size": {"width": 896, "height": 896},
            "pixel_bbox": box, "normalized_bbox": normalized,
            "coordinate_convention": "original pixel outer edges; nonzero mask max+1",
            "source_bbox_in_processed_space": [v * 896 / d for v, d in zip(box, dims, strict=True)],
            "normalized_bbox_in_processed_space": [v * 896 / 1000 for v in normalized],
            "outward_coverage": True, "quantization_verified": True, "resized_coordinate_consistency_verified": True}
        neutral = f"images/input-{index:04d}.png"
        target = scratch / neutral
        copies.append((source, target))
        view_trl.append({**expected_t, "images": [neutral]})
        view_factory.append({**expected_f, "images": [neutral]})
        cases.append({"sample_id": sample["id"], "image_path": target, "image_sha256": source_sha,
            "annotation_sha256": mask_sha, "geometry": geometry})
    scratch.mkdir(exist_ok=False)
    for source, target in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    for name, rows in (("trl", view_trl), ("llamafactory", view_factory)):
        (scratch / name).mkdir()
        (scratch / name / "train.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    _write(scratch / "dataset_info.json", {"medical_vqa_train": {"file_name": "llamafactory/train.jsonl", "formatting": "sharegpt",
        "columns": {"messages": "conversations", "images": "images"},
        "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "gpt"}}})
    return cases


def _pins(root):
    root = Path(root)
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Framework evidence contains a symlink")
        if path.is_file():
            result[path.relative_to(root).as_posix()] = _sha(path)
        elif not path.is_dir():
            raise ValueError("Framework evidence is not a regular file or directory")
    return result


def _validate_worker_result(result, framework, receipt, receipt_sha):
    """Reject stale or partial worker claims, including missing boundary controls."""
    if not isinstance(result, dict):
        raise ValueError("Framework did not pass complete evaluation preprocessing")
    original = result.get("original") if isinstance(result.get("original"), dict) else {}
    controls = result.get("negative_controls") if isinstance(result.get("negative_controls"), dict) else {}
    batches = original.get("batches")
    if (result.get("status") != "passed" or result.get("framework") != framework
            or result.get("version") != VERSION or result.get("code_files") != receipt["code_files"]
            or result.get("processor_files") != receipt["processor_files"]
            or result.get("worker_inputs_sha256") != receipt_sha
            or type(result.get("formal_training_rows_created")) is not int
            or result["formal_training_rows_created"] != 0
            or result.get("training_started") is not False or result.get("model_weights_loaded") is not False
            or result.get("multi_image_order_verified") is not True
            or any(controls.get(key) is not True for key in CONTROLS)
            or type(original.get("samples")) is not int or original.get("samples") != receipt["accepted"]
            or type(original.get("images")) is not int or original.get("images") != receipt["accepted"]
            or any(original.get(flag) is not True for flag in FLAGS)
            or type(original.get("batch_count")) is not int or original["batch_count"] < 1
            or not isinstance(batches, list) or len(batches) != original["batch_count"]):
        raise ValueError("Framework did not pass complete evaluation preprocessing")


def _worker(framework, source, reference, trial, processor_path, receipt_path, scratch, batch_size):
    from .framework_validation import (_load_processor, _versions, _trl_check, _factory_check,
        _batched_real_export, _synthetic_package, _check_batch, _check_order)
    from .localization_framework import configure_localization_profile, validate_localization_batch
    receipt_path, scratch = Path(receipt_path), Path(scratch)
    receipt_abs = receipt_path.absolute()
    if (".." in receipt_abs.parts or not receipt_path.is_file()
            or any(p.is_symlink() for p in (receipt_abs, *receipt_abs.parents))):
        raise ValueError("Worker receipt path contains a symlink")
    receipt = json.loads(receipt_path.read_text())
    if not isinstance(receipt, dict):
        raise ValueError("Worker receipt must be an object")
    receipt_sha256 = _sha(receipt_path)
    if (type(batch_size) is not int or batch_size < 1
            or receipt.get("version") != VERSION or receipt.get("purpose") != "evaluation_only"
            or type(receipt.get("batch_size")) is not int or receipt.get("batch_size") != batch_size
            or framework not in ("trl", "llamafactory")
            or str(source) != receipt.get("source_directory")
            or str(reference) != receipt.get("reference_directory")
            or str(trial) != receipt.get("trial_directory")
            or str(processor_path) != receipt.get("processor_directory")):
        raise ValueError("Worker receipt purpose/version/batch differs")
    scratch_abs = scratch.absolute()
    if (".." in scratch_abs.parts or scratch.is_symlink() or not scratch.is_dir()
            or scratch.resolve() == receipt_path.parent.resolve()
            or not scratch.resolve().is_relative_to(receipt_path.parent.resolve())
            or any(p.is_symlink() for p in (scratch_abs, *scratch_abs.parents))):
        raise ValueError("Worker scratch must be an isolated output child")
    _worker_inputs(trial, processor_path, receipt, source=source, reference=reference)
    cases = _view(trial, scratch / "loader-view", question=receipt["common_question"])
    if len(cases) != receipt["accepted"]:
        raise ValueError("Worker loader view omitted accepted examples")
    processor = _load_processor(processor_path)
    profile = configure_localization_profile(processor, cases)
    if framework == "trl":
        checker = lambda package, proc, limit, **kwargs: _trl_check(package, proc, limit, **kwargs)
    else:
        checker = lambda package, proc, limit, **kwargs: _factory_check(package, proc, limit, scratch / "lf", **kwargs)
    original = _batched_real_export(checker, scratch / "loader-view", processor, len(cases), batch_size,
        localization_cases=cases, localization_profile=profile, framework=framework)
    fixture = _synthetic_package(scratch / "clearly-synthetic-control")
    batch, expected, images = checker(fixture, processor, 3)
    synthetic = _check_batch(batch, expected, processor, images)
    _check_order(batch)
    controls = {}
    bad = copy.deepcopy(batch)
    bad["labels"][0, 0] = bad["input_ids"][0, 0]
    try:
        _check_batch(bad, expected, processor, images)
    except ValueError:
        controls["prompt_supervision_error_rejected"] = True
    else:
        raise ValueError("Prompt supervision negative control was accepted")
    bad = copy.deepcopy(batch)
    for key in ("input_ids", "labels", "attention_mask"):
        bad[key] = bad[key][:, :3]
    try:
        _check_batch(bad, expected, processor, images)
    except ValueError:
        controls["truncation_rejected"] = True
    else:
        raise ValueError("Truncation negative control was accepted")
    bad = copy.deepcopy(batch)
    bad["pixel_values"][0] = bad["pixel_values"][1].clone()
    try:
        _check_order(bad)
    except ValueError:
        controls["multi_image_order_error_rejected"] = True
    else:
        raise ValueError("Multi-image order negative control was accepted")
    real, _, _ = checker(scratch / "loader-view", processor, min(batch_size, len(cases)))
    real["pixel_values"] = real["pixel_values"].flip(-1)
    try:
        validate_localization_batch(real, processor, cases[:min(batch_size, len(cases))], profile)
    except ValueError:
        controls["spatial_flip_rejected"] = True
    else:
        raise ValueError("Spatial flip negative control was accepted")
    _worker_inputs(trial, processor_path, receipt, source=source, reference=reference)
    if _sha(receipt_path) != receipt_sha256:
        raise ValueError("Worker receipt bytes changed")
    result = {"version": VERSION, "status": "passed", "framework": framework, "versions": _versions(),
        "original_split": "development_evaluation_only", "temporary_loader_split_name": "train",
        "formal_training_rows_created": 0, "training_started": False, "model_weights_loaded": False,
        "original": original, "clearly_synthetic_control": synthetic, "multi_image_order_verified": True,
        "negative_controls": controls, "processor_files": receipt["processor_files"],
        "code_files": receipt["code_files"], "worker_inputs_sha256": receipt_sha256,
        "annotation_sha256_meaning": "derived CT-aligned source mask PNG SHA, not a tumor contour or clinical truth",
        "medical_accuracy": "not_established", "visual_answerability": "not_independently_verified"}
    _validate_worker_result(result, framework, receipt, receipt_sha256)
    return result


def validate_trial_frameworks(source, reference, trial, processor, output, trl_python, llamafactory_python,
                              *, batch_size=2, timeout=600):
    if (type(batch_size) is not int or batch_size < 1 or type(timeout) not in (int, float)
            or not math.isfinite(timeout) or timeout < 1):
        raise ValueError("Invalid framework limits")
    from .spine_trial import verify_trial, QUESTION
    from .framework_validation import _processor_hashes
    source, reference, trial, processor = (
        _input_path(p, True) for p in (source, reference, trial, processor))
    output = _output_path(output, (source, reference, trial, processor))
    executables = {"trl": _python_executable(trl_python), "llamafactory": _python_executable(llamafactory_python)}
    code_files = _implementation_hashes()
    parent_verification = verify_trial(source, reference, trial)
    validate_implementation_pins(code_files, _implementation_hashes())
    if (not isinstance(parent_verification, dict)
            or parent_verification.get("status") != "passed"
            or type(parent_verification.get("accepted")) is not int
            or parent_verification["accepted"] < 1):
        raise ValueError("Parent trial verification did not pass")
    source_before, ref_before, before = _pins(source), _pins(reference), _pins(trial)
    processor_files = _processor_hashes(processor)
    receipt = {"version": VERSION, "source_files": source_before, "reference_files": ref_before,
        "trial_files": before, "processor_files": processor_files,
        "code_files": code_files, "purpose": "evaluation_only", "batch_size": batch_size,
        "accepted": parent_verification["accepted"], "common_question": QUESTION,
        "source_directory": str(source), "reference_directory": str(reference),
        "trial_directory": str(trial), "processor_directory": str(processor),
        "source_manifest_sha256": _sha(source / "manifest.json"),
        "reference_manifest_sha256": _sha(reference / "manifest.json"),
        "trial_manifest_sha256": _sha(trial / "manifest.json"),
        "parent_verification_sha256": hashlib.sha256(json.dumps(parent_verification, sort_keys=True,
            ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
        "parent_verification_status": parent_verification["status"], "executables": executables}
    output.mkdir(exist_ok=False)
    receipt_path = output / "worker-inputs.json"
    _write(receipt_path, receipt)
    receipt_sha256 = _sha(receipt_path)
    results = {}
    for name, python in executables.items():
        _worker_inputs(trial, processor, receipt, source=source, reference=reference)
        if _sha(receipt_path) != receipt_sha256:
            raise ValueError("Parent receipt bytes changed")
        env = os.environ.copy()
        env.update(PYTHONPATH=str(Path(__file__).resolve().parents[1]), HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
            CUDA_VISIBLE_DEVICES="")
        with tempfile.TemporaryDirectory(prefix=".spine-eval-" + name + "-", dir=output) as temp:
            command = [python, "-m", "finetune_data_lab.spine_trial_framework", "--worker", name,
                "--source", str(source), "--reference", str(reference),
                "--trial", str(trial), "--processor", str(processor), "--receipt", str(receipt_path),
                "--scratch", temp, "--output", str(output / (name + ".json")), "--batch-size", str(batch_size)]
            with (output / (name + ".log")).open("w") as log:
                process = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
            if process.returncode:
                raise RuntimeError(f"{name} preprocessing failed; inspect {output / (name + '.log')}")
        results[name] = json.loads((output / (name + ".json")).read_text())
        _worker_inputs(trial, processor, receipt, source=source, reference=reference)
        _validate_worker_result(results[name], name, receipt, receipt_sha256)
    final_parent = verify_trial(source, reference, trial)
    _worker_inputs(trial, processor, receipt, source=source, reference=reference)
    if (_sha(receipt_path) != receipt_sha256 or final_parent != parent_verification
            or _sha(source / "manifest.json") != receipt["source_manifest_sha256"]
            or _sha(reference / "manifest.json") != receipt["reference_manifest_sha256"]
            or source_before != _pins(source) or ref_before != _pins(reference)
            or before != _pins(trial) or _processor_hashes(processor) != receipt["processor_files"]):
        raise ValueError("Framework validation mutated its inputs")
    result = {"version": VERSION, "status": "passed",
        "scope": "actual CPU preprocessing of evaluation-only anatomy engineering examples",
        "frameworks": results, "original_split": "development_evaluation_only", "formal_training_rows_created": 0,
        "training_started": False, "model_weights_loaded": False, "input_files_unchanged": True,
        "source_manifest_sha256": receipt["source_manifest_sha256"],
        "reference_manifest_sha256": receipt["reference_manifest_sha256"],
        "trial_manifest_sha256": _sha(trial / "manifest.json"), "worker_inputs_sha256": receipt_sha256,
        "medical_accuracy": "not_established", "visual_answerability": "not_independently_verified"}
    _write(output / "report.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("trl", "llamafactory"))
    for name in ("source", "reference", "trial", "processor", "output", "receipt", "scratch",
                 "trl-python", "llamafactory-python"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    if args.worker:
        if any(getattr(args, name) is None for name in ("source", "reference", "trial", "processor", "receipt", "scratch", "output")):
            raise ValueError("Worker requires source, reference, trial, processor, receipt, scratch, and output")
        if (type(args.batch_size) is not int or args.batch_size < 1
                or type(args.timeout) not in (int, float) or not math.isfinite(args.timeout) or args.timeout < 1):
            raise ValueError("Invalid framework limits")
        receipt_abs = args.receipt.absolute()
        output_abs = args.output.absolute()
        if (".." in receipt_abs.parts or any(p.is_symlink() for p in (receipt_abs, *receipt_abs.parents))):
            raise ValueError("Worker receipt path contains a symlink")
        if (".." in output_abs.parts or output_abs.name != args.worker + ".json"
                or output_abs.parent != receipt_abs.parent
                or output_abs.parent.resolve() != receipt_abs.parent.resolve()
                or output_abs.exists() or any(p.is_symlink() for p in (output_abs, *output_abs.parents))):
            raise ValueError("Worker report must be a new receipt-neighbour file")
        result = _worker(args.worker, args.source, args.reference, args.trial, args.processor,
                         args.receipt, args.scratch, args.batch_size)
        _write(args.output, result)
    else:
        if (type(args.batch_size) is not int or args.batch_size < 1
                or type(args.timeout) not in (int, float) or not math.isfinite(args.timeout) or args.timeout < 1):
            raise ValueError("Invalid framework limits")
        result = validate_trial_frameworks(args.source, args.reference, args.trial, args.processor, args.output,
            args.trl_python, args.llamafactory_python, batch_size=args.batch_size, timeout=args.timeout)
    print(json.dumps({"status": result["status"], "training_started": False}))


if __name__ == "__main__":
    main()
