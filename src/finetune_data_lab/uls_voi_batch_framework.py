"""Real CPU preprocessing of train-intended ULS candidates, without training.

Candidate eligibility is never promoted. The parent verifies the complete source
contract; model-free children load exact clean adapters only in temporary train
views, with frozen inputs, ordered ranges and per-example token receipts.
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
import tempfile

from .uls_voi_framework import (_pins, _write, _rows, _contained,
                                _python_executable, _output_path)

VERSION = "uls-voi-candidate-batch-framework-preprocessing-1"
PACKAGE_PURPOSE = "source_supervised_preprocessing_candidates"
SPLIT = "train_candidate_only"
CONTROLS = ("prompt_supervision_error_rejected", "truncation_rejected",
            "multi_image_order_error_rejected", "spatial_flip_rejected")
FLAGS = ("all_selected_rows_covered", "prompt_mask_verified", "answer_boundary_verified",
         "image_mask_verified", "padding_mask_verified", "no_truncation")
# Include the parent source-verification closure as well as worker modules. No
# source parser or orchestration model is imported by a child just to pin bytes.
IMPLEMENTATIONS = ("__init__.py", "uls_voi_batch_framework.py", "uls_voi_batch.py",
    "uls_voi_framework.py", "uls_voi_trial.py", "framework_validation.py",
    "localization_framework.py", "quality.py", "models.py", "benchmark_raw_images.py",
    "benchmark_documents.py", "grayscale16.py")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _implementation_hashes():
    return {name: _sha(Path(__file__).with_name(name)) for name in IMPLEMENTATIONS}


def validate_implementation_pins(expected, observed):
    if (not isinstance(expected, dict) or not isinstance(observed, dict)
            or set(expected) != set(IMPLEMENTATIONS) or set(observed) != set(IMPLEMENTATIONS)
            or any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None
                   for value in (*expected.values(), *observed.values())) or expected != observed):
        raise ValueError("Batch framework implementation bytes changed")


def _input_path(value, directory):
    path = Path(value).absolute()
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("Batch input aliases are forbidden")
    if (directory and not path.is_dir()) or (not directory and not path.is_file()):
        raise ValueError("Batch input has wrong file/directory type")
    return path.resolve(strict=True)


def _input_pins(acqroot, candidates, official_split, benchmark, package):
    return {"acquisition_files": _pins(acqroot), "candidates_sha256": _sha(candidates),
            "official_split_sha256": _sha(official_split), "benchmark_manifest_sha256": _sha(benchmark),
            "package_files": _pins(package)}


def _candidate_rows(package, question):
    """Validate exact candidate adapters and geometry before creating any view."""
    from PIL import Image

    manifest = json.loads((package / "manifest.json").read_text())
    if (not isinstance(manifest, dict) or manifest.get("purpose") != PACKAGE_PURPOSE or manifest.get("intended_split") != "train"
            or manifest.get("training_eligible") is not False):
        raise ValueError("Package must remain train-intended candidates with eligibility false")
    if any(package.rglob("train.jsonl")) or any(package.rglob("eval.jsonl")):
        raise ValueError("Formal train/eval adapters cannot substitute candidate adapters")
    samples = _rows(package / "accepted.jsonl")
    trl = _rows(package / "trl/candidates.jsonl")
    factory = _rows(package / "llamafactory/candidates.jsonl")
    if (not samples or len(samples) != len(trl) or len(samples) != len(factory)
            or any(not isinstance(s, dict) or not isinstance(s.get("id"), str) or not s["id"] for s in samples)
            or len({s["id"] for s in samples}) != len(samples)):
        raise ValueError("Candidate adapters must cover every unique accepted example")
    cases, view_rows = [], {"trl": [], "llamafactory": []}
    image_paths = set()
    for index, (sample, trow, frow) in enumerate(zip(samples, trl, factory, strict=True)):
        paths, qa = sample.get("images"), sample.get("qa")
        if (sample.get("split") != SPLIT or sample.get("intended_split") != "train"
                or sample.get("training_eligible") is not False or not isinstance(paths, list)
                or len(paths) != 1 or not isinstance(paths[0], str) or not paths[0].startswith("images/")
                or paths[0] in image_paths or not isinstance(qa, dict) or set(qa) != {"question", "answer"}
                or qa["question"] != question or not isinstance(qa["answer"], str)):
            raise ValueError("Only unique clean one-image train-intended candidates are supported")
        image_paths.add(paths[0])
        expected_t = {"prompt": [{"role": "user", "content": [{"type": "image"},
            {"type": "text", "text": question}]}],
            "completion": [{"role": "assistant", "content": [{"type": "text", "text": qa["answer"]}]}],
            "images": paths}
        expected_f = {"conversations": [{"from": "human", "value": "<image>" + question},
            {"from": "gpt", "value": qa["answer"]}], "images": paths}
        if trow != expected_t or frow != expected_f:
            raise ValueError("Candidate adapter order, image, answer or private field differs")
        image_path = _contained(package, paths[0])
        if _sha(image_path) != sample.get("image_sha256"):
            raise ValueError("Candidate image bytes changed")
        with Image.open(image_path) as image:
            image.load()
            if image.format != "PNG" or image.getexif().get(274) not in (None, 1):
                raise ValueError("Candidate display must be a clean unrotated PNG")
            width, height = image.size
        reference = sample.get("reference")
        if not isinstance(reference, dict):
            raise ValueError("Missing source reference sidecar")
        mask_name = reference.get("reference_mask")
        if not isinstance(mask_name, str) or not mask_name.startswith("reference_masks/"):
            raise ValueError("Mask must remain a reference sidecar")
        mask_path = _contained(package, mask_name)
        if _sha(mask_path) != reference.get("mask_sha256"):
            raise ValueError("Candidate source mask bytes changed")
        with Image.open(mask_path) as mask:
            mask.load()
            colors = mask.getcolors(maxcolors=3)
            values = {v for _, v in colors} if colors else set()
            if (mask.format != "PNG" or mask.mode != "L" or mask.size != (width, height)
                    or mask.getexif().get(274) not in (None, 1) or not values
                    or not (values <= {0, 1} or values <= {0, 255}) or mask.getbbox() is None):
                raise ValueError("Source mask must be paired, binary and nonempty")
            mask_box = list(mask.getbbox())
        box = reference.get("pixel_bbox")
        if (not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box)
                or not 0 <= box[0] < box[2] <= width or not 0 <= box[1] < box[3] <= height
                or box != mask_box):
            raise ValueError("Candidate mask outer-edge box differs")
        dims = [width, height, width, height]
        normalized = [v * 1000 // d if i < 2 else (v * 1000 + d - 1) // d
                      for i, (v, d) in enumerate(zip(box, dims, strict=True))]
        try:
            answer = json.loads(qa["answer"])
        except (ValueError, TypeError):
            raise ValueError("Candidate answer has invalid outward quantization") from None
        if (not isinstance(answer, list) or len(answer) != 4 or any(type(v) is not int for v in answer)
                or answer != normalized or reference.get("normalized_bbox") != normalized):
            raise ValueError("Candidate answer differs from integer outward quantization")
        geometry = {"original_size": {"width": width, "height": height},
            "processed_size": {"width": 896, "height": 896}, "pixel_bbox": box,
            "normalized_bbox": normalized, "coordinate_convention": "original pixel outer edges; nonzero mask max+1",
            "source_bbox_in_processed_space": [v * 896 / d for v, d in zip(box, dims, strict=True)],
            "normalized_bbox_in_processed_space": [v * 896 / 1000 for v in normalized],
            "outward_coverage": True, "quantization_verified": True,
            "resized_coordinate_consistency_verified": True, "physical_units_required": False}
        neutral = f"images/input-{index:04d}.png"
        cases.append({"sample_id": sample["id"], "source_image": image_path, "neutral_image": neutral,
            "image_sha256": _sha(image_path), "annotation_sha256": reference["mask_sha256"], "geometry": geometry})
        view_rows["trl"].append({**expected_t, "images": [neutral]})
        view_rows["llamafactory"].append({**expected_f, "images": [neutral]})
    return cases, view_rows


def _view(package, scratch, *, question):
    package, scratch = Path(package), Path(scratch)
    if scratch.exists() or scratch.is_symlink():
        raise ValueError("Candidate loader view must be a new directory")
    if (scratch.resolve().is_relative_to(package.resolve()) or package.resolve().is_relative_to(scratch.resolve())
            or any(p.is_symlink() for p in scratch.parents)):
        raise ValueError("Candidate loader view overlaps evidence or an alias")
    cases, adapters = _candidate_rows(package, question)
    scratch.mkdir(exist_ok=False)
    for case in cases:
        target = scratch / case.pop("neutral_image")
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(case.pop("source_image").read_bytes())
        case["image_path"] = target
    for name, rows in adapters.items():
        (scratch / name).mkdir()
        (scratch / name / "train.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    _write(scratch / "dataset_info.json", {"medical_vqa_train": {
        "file_name": "llamafactory/train.jsonl", "formatting": "sharegpt",
        "columns": {"messages": "conversations", "images": "images"},
        "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "gpt"}}})
    return cases


def _receipt_paths(receipt):
    names = ("acquisition_directory", "candidates_path", "official_split_path", "benchmark_manifest_path",
             "package_directory", "processor_directory")
    if any(not isinstance(receipt.get(name), str) for name in names):
        raise ValueError("Worker receipt has missing source paths")
    return tuple(_input_path(receipt[name], name.endswith("directory")) for name in names)


def _worker_inputs(paths, receipt):
    from .framework_validation import _processor_hashes
    validate_implementation_pins(receipt["code_files"], _implementation_hashes())
    acq, candidates, split, benchmark, package, processor = paths
    if (_input_pins(acq, candidates, split, benchmark, package) != receipt["input_pins"]
            or _processor_hashes(processor) != receipt["processor_files"]):
        raise ValueError("Worker candidate/source/metadata/benchmark/processor inputs changed")
    external = receipt.get("development_reference_files")
    if (not isinstance(external, dict) or not external
            or any(_sha(_input_path(path, False)) != expected for path, expected in external.items())):
        raise ValueError("Worker fixed development reference inputs changed")


def _capture_checker(checker, cases, token_rows):
    """Retain per-example counts/hashes from actual framework tensors and IDs."""
    def capture(package, processor, limit, **kwargs):
        start = kwargs.get("offset", 0)
        if start != len(token_rows) or type(limit) is not int or limit < 1:
            raise ValueError("Framework capture omitted, repeated or reordered candidate range")
        batch, expected, images = checker(package, processor, limit, **kwargs)
        if len(expected) != limit or len(batch["labels"]) != limit or start + limit > len(cases):
            raise ValueError("Framework capture lost candidate rows")
        for local, (prompt, answer) in enumerate(expected):
            actual = [v for v in batch["labels"][local].tolist() if v != -100]
            if actual != answer or not answer:
                raise ValueError("Per-example actual answer supervision changed")
            token_rows.append({"index": start + local, "sample_id": cases[start + local]["sample_id"],
                "prompt_tokens": len(prompt), "expected_answer_tokens": len(answer),
                "actual_supervised_tokens": len(actual), "answer_token_ids_sha256": _digest(answer),
                "prompt_token_ids_sha256": _digest(prompt), "answer_supervision_verified": True})
        return batch, expected, images
    return capture


def _validate_worker_result(result, framework, receipt, receipt_sha):
    original = result.get("original", {})
    count, size = receipt["accepted"], receipt["batch_size"]
    ids = receipt["ordered_sample_ids"]
    if (result.get("version") != VERSION or result.get("status") != "passed"
            or result.get("purpose") != PACKAGE_PURPOSE or result.get("intended_split") != "train"
            or result.get("training_eligible") is not False or result.get("framework") != framework
            or result.get("code_files") != receipt["code_files"] or result.get("processor_files") != receipt["processor_files"]
            or result.get("worker_inputs_sha256") != receipt_sha or result.get("formal_training_rows_created") != 0
            or result.get("training_started") is not False or result.get("model_weights_loaded") is not False
            or result.get("original_split") != SPLIT or result.get("temporary_loader_split_name") != "train"
            or result.get("source_use_eligibility_determined") is not False
            or result.get("metric_measurement_validated") is not False or result.get("medical_accuracy") != "not_established"
            or result.get("multi_image_order_verified") is not True
            or any(result.get("negative_controls", {}).get(key) is not True for key in CONTROLS)
            or type(original.get("samples")) is not int or original.get("samples") != count
            or type(original.get("images")) is not int or original.get("images") != count
            or original.get("batch_size") != size or any(original.get(flag) is not True for flag in FLAGS)):
        raise ValueError("Framework did not pass complete train-candidate preprocessing")
    batches = original.get("batches")
    expected_ranges = [(start, min(start + size, count)) for start in range(0, count, size)]
    if not isinstance(batches, list) or len(batches) != len(expected_ranges) or original.get("batch_count") != len(batches):
        raise ValueError("Framework batch coverage or tail is missing")
    observed_ids, observed_rows, shapes = [], [], []
    for batch, (start, stop), adapter_sha in zip(batches, expected_ranges,
            receipt["adapter_batch_sha256"][framework], strict=True):
        rows = batch.get("localization_geometry", {}).get("rows", [])
        shape = [stop - start, 3, 896, 896]
        if (batch.get("start") != start or batch.get("stop") != stop or batch.get("samples") != stop-start
                or batch.get("images") != stop-start or batch.get("pixel_values_shape") != shape
                or batch.get("adapter_rows_sha256") != adapter_sha
                or batch.get("localization_geometry", {}).get("status") != "passed"
                or batch.get("localization_geometry", {}).get("samples") != stop-start
                or [r.get("sample_id") for r in rows] != ids[start:stop]
                or any(batch.get(flag) is not True for flag in FLAGS if flag != "all_selected_rows_covered")):
            raise ValueError("Framework batch range/order/pixels/adapter digest differs")
        for row in rows:
            expected_case = receipt["case_geometry"][row["sample_id"]]
            if (row.get("independent_full_resize_pixels_verified") is not True
                    or row.get("quantization_verified") is not True or row.get("outward_coverage") is not True
                    or any(row.get(key) != value for key, value in expected_case.items())
                    or type(row.get("maximum_absolute_pixel_error")) not in (int, float)
                    or not math.isfinite(row["maximum_absolute_pixel_error"])
                    or not 0 <= row["maximum_absolute_pixel_error"] <= 1e-6):
                raise ValueError("Framework pixel geometry was not verified")
        profile = batch["localization_geometry"].get("profile", {})
        if (profile.get("full_image_resize_only") is not True
                or any(profile.get(flag) is not False for flag in ("crop", "padding", "pan_and_scan", "rotation"))
                or profile != original.get("localization_geometry", {}).get("profile")):
            raise ValueError("Framework changed whole-image geometry profile")
        observed_ids.extend(r["sample_id"] for r in rows)
        observed_rows.extend(rows)
        shapes.append(shape)
    geometry = original.get("localization_geometry", {})
    token_rows = result.get("per_example_tokens", [])
    if (observed_ids != ids or geometry.get("rows") != observed_rows or geometry.get("status") != "passed"
            or original.get("pixel_values_shapes") != shapes or geometry.get("samples") != count
            or len(token_rows) != count or [r.get("index") for r in token_rows] != list(range(count))
            or [r.get("sample_id") for r in token_rows] != ids
            or any(type(r.get("actual_supervised_tokens")) is not int or r["actual_supervised_tokens"] < 1
                   or type(r.get("expected_answer_tokens")) is not int
                   or r.get("expected_answer_tokens") != r["actual_supervised_tokens"]
                   or r.get("answer_supervision_verified") is not True
                   or type(r.get("prompt_tokens")) is not int or r["prompt_tokens"] < 1
                   or any(not isinstance(r.get(field), str) or re.fullmatch(r"[0-9a-f]{64}", r[field]) is None
                          for field in ("answer_token_ids_sha256", "prompt_token_ids_sha256")) for r in token_rows)
            or sum(r["actual_supervised_tokens"] for r in token_rows) != original.get("supervised_tokens")
            or sum(b.get("supervised_tokens", -1) for b in batches) != original.get("supervised_tokens")):
        raise ValueError("Framework ordered rows or per-example answer token totals differ")
    for batch, (start, stop) in zip(batches, expected_ranges, strict=True):
        if sum(r["actual_supervised_tokens"] for r in token_rows[start:stop]) != batch.get("supervised_tokens"):
            raise ValueError("Framework per-example tokens do not match their batch")


def _worker(framework, receipt_path, scratch, batch_size):
    from .framework_validation import (_load_processor, _versions, _trl_check, _factory_check,
        _batched_real_export, _synthetic_package, _check_batch, _check_order)
    from .localization_framework import configure_localization_profile, validate_localization_batch

    receipt = json.loads(receipt_path.read_text())
    receipt_sha = _sha(receipt_path)
    if (receipt.get("version") != VERSION or receipt.get("purpose") != PACKAGE_PURPOSE
            or receipt.get("intended_split") != "train" or receipt.get("training_eligible") is not False
            or receipt.get("batch_size") != batch_size or framework not in ("trl", "llamafactory")):
        raise ValueError("Worker candidate receipt purpose/version/limits differ")
    paths = _receipt_paths(receipt)
    acq, candidates, split, benchmark, package, processor_path = paths
    if (scratch.is_symlink() or not scratch.is_dir() or scratch == receipt_path.parent
            or not scratch.resolve().is_relative_to(receipt_path.parent.resolve())
            or any(p.is_symlink() for p in (scratch, *scratch.parents))):
        raise ValueError("Worker scratch must be an isolated output child")
    _worker_inputs(paths, receipt)
    cases = _view(package, scratch / "loader-view", question=receipt["common_question"])
    if [c["sample_id"] for c in cases] != receipt["ordered_sample_ids"] or len(cases) != receipt["accepted"]:
        raise ValueError("Worker candidate order/coverage changed")
    processor = _load_processor(processor_path)
    profile = configure_localization_profile(processor, cases)
    checker = _trl_check if framework == "trl" else lambda p, proc, limit, **kw: _factory_check(
        p, proc, limit, scratch / "lf", **kw)
    token_rows = []
    original = _batched_real_export(_capture_checker(checker, cases, token_rows), scratch / "loader-view",
        processor, len(cases), batch_size, localization_cases=cases, localization_profile=profile, framework=framework)
    fixture = _synthetic_package(scratch / "clearly-synthetic-control")
    batch, expected, images = checker(fixture, processor, 3)
    synthetic = _check_batch(batch, expected, processor, images)
    _check_order(batch)
    controls = {}
    bad = copy.deepcopy(batch); bad["labels"][0, 0] = bad["input_ids"][0, 0]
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
    bad = copy.deepcopy(batch); bad["pixel_values"][0] = bad["pixel_values"][1].clone()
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
    _worker_inputs(paths, receipt)
    if _sha(receipt_path) != receipt_sha:
        raise ValueError("Worker receipt bytes changed")
    result = {"version": VERSION, "status": "passed", "framework": framework, "versions": _versions(),
        "purpose": PACKAGE_PURPOSE, "intended_split": "train", "training_eligible": False,
        "original_split": SPLIT, "temporary_loader_split_name": "train", "formal_training_rows_created": 0,
        "training_started": False, "model_weights_loaded": False, "original": original,
        "per_example_tokens": token_rows, "clearly_synthetic_control": synthetic,
        "multi_image_order_verified": True, "negative_controls": controls,
        "processor_files": receipt["processor_files"], "code_files": receipt["code_files"],
        "worker_inputs_sha256": receipt_sha, "medical_accuracy": "not_established",
        "metric_measurement_validated": False, "source_use_eligibility_determined": False}
    _validate_worker_result(result, framework, receipt, receipt_sha)
    return result


def validate_batch_frameworks(acqroot, candidates, official_split, benchmark_manifest, package,
                            processor, output, trl_python, llamafactory_python, *, batch_size=3, timeout=900):
    if (type(batch_size) is not int or batch_size < 1 or type(timeout) not in (int, float)
            or timeout < 1 or not math.isfinite(timeout)):
        raise ValueError("Invalid batch framework limits")
    from .uls_voi_batch import verify_batch, QUESTION, DEVELOPMENT_ROOT, DEVELOPMENT_PINS
    from .framework_validation import _processor_hashes

    paths = tuple(_input_path(p, directory) for p, directory in zip(
        (acqroot, candidates, official_split, benchmark_manifest, package, processor),
        (True, False, False, False, True, True), strict=True))
    acq, candidates, split, benchmark, package, processor = paths
    development_root = _input_path(DEVELOPMENT_ROOT, True)
    development_files = {str(_contained(development_root, name)): expected for name, expected in DEVELOPMENT_PINS.items()}
    if any(_sha(Path(name)) != expected for name, expected in development_files.items()):
        raise ValueError("Fixed development reference bytes changed")
    output = _output_path(output, (*paths, development_root))
    executables = {"trl": _python_executable(trl_python), "llamafactory": _python_executable(llamafactory_python)}
    code = _implementation_hashes()
    before = _input_pins(acq, candidates, split, benchmark, package)
    parent = verify_batch(acq, candidates, split, benchmark, package)
    validate_implementation_pins(code, _implementation_hashes())
    cases, adapters = _candidate_rows(package, QUESTION)
    if parent.get("status") != "passed" or type(parent.get("accepted")) is not int or parent.get("accepted") != len(cases):
        raise ValueError("Parent batch verification did not pass complete accepted candidates")
    if _input_pins(acq, candidates, split, benchmark, package) != before:
        raise ValueError("Parent verification inputs changed")
    processor_files = _processor_hashes(processor)
    receipt = {"version": VERSION, "purpose": PACKAGE_PURPOSE, "intended_split": "train", "training_eligible": False,
        "batch_size": batch_size, "common_question": QUESTION, "accepted": len(cases),
        "ordered_sample_ids": [c["sample_id"] for c in cases], "input_pins": before,
        "case_geometry": {c["sample_id"]: {**c["geometry"], "image_sha256": c["image_sha256"],
            "annotation_sha256": c["annotation_sha256"]} for c in cases},
        "processor_files": processor_files, "code_files": code,
        "development_reference_files": development_files,
        "acquisition_directory": str(acq), "candidates_path": str(candidates), "official_split_path": str(split),
        "benchmark_manifest_path": str(benchmark), "package_directory": str(package), "processor_directory": str(processor),
        "package_manifest_sha256": _sha(package / "manifest.json"), "parent_verification_sha256": _digest(parent),
        "adapter_batch_sha256": {name: [_digest(rows[start:start+batch_size])
            for start in range(0, len(rows), batch_size)] for name, rows in adapters.items()}, "executables": executables}
    output.mkdir(exist_ok=False)
    receipt_path = output / "worker-inputs.json"; _write(receipt_path, receipt)
    receipt_sha = _sha(receipt_path)
    results = {}
    for framework, python in executables.items():
        _worker_inputs(paths, receipt)
        if _sha(receipt_path) != receipt_sha:
            raise ValueError("Parent batch receipt bytes changed")
        environment = os.environ.copy()
        environment.update(PYTHONPATH=str(Path(__file__).resolve().parents[1]), HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
        with tempfile.TemporaryDirectory(prefix=".uls-candidate-"+framework+"-", dir=output) as temporary:
            command = [python, "-m", "finetune_data_lab.uls_voi_batch_framework", "--worker", framework,
                "--receipt", str(receipt_path), "--scratch", temporary, "--output", str(output/(framework+".json")),
                "--batch-size", str(batch_size)]
            with (output / (framework+".log")).open("w") as log:
                process = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
            if process.returncode:
                raise RuntimeError(f"{framework} candidate preprocessing failed; inspect {output/(framework+'.log')}")
        results[framework] = json.loads((output / (framework+".json")).read_text())
        _worker_inputs(paths, receipt)
        _validate_worker_result(results[framework], framework, receipt, receipt_sha)
    final_parent = verify_batch(acq, candidates, split, benchmark, package)
    _worker_inputs(paths, receipt)
    if _sha(receipt_path) != receipt_sha or final_parent != parent:
        raise ValueError("Batch validation mutated source or receipt inputs")
    report = {"version": VERSION, "status": "passed", "purpose": PACKAGE_PURPOSE, "intended_split": "train",
        "training_eligible": False, "accepted": len(cases), "framework_verified_candidate_rows": len(cases),
        "scope": "actual CPU preprocessing of all source-mask-relative pixel localization candidates",
        "frameworks": results, "original_split": SPLIT, "formal_training_rows_created": 0,
        "training_started": False, "model_weights_loaded": False, "input_files_unchanged": True,
        "package_manifest_sha256": receipt["package_manifest_sha256"], "worker_inputs_sha256": receipt_sha,
        "metric_measurement_validated": False, "medical_accuracy": "not_established",
        "source_use_eligibility_determined": False}
    _write(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("trl", "llamafactory"), required=True)
    for name in ("receipt", "scratch", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=3)
    args = parser.parse_args()
    if (args.output.name != args.worker+".json" or args.output.parent != args.receipt.parent
            or args.output.exists() or any(p.is_symlink() for p in (args.output, *args.output.parents))):
        raise ValueError("Worker report must be a new receipt-neighbour file")
    result = _worker(args.worker, args.receipt, args.scratch, args.batch_size)
    _write(args.output, result)
    print(json.dumps({"status": result["status"], "training_started": False}))


if __name__ == "__main__":
    main()
