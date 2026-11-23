"""Real, offline MedGemma preprocessing for all case-diagnosis input views.

Evaluation rows enter an ephemeral loader view only, never a training release.
Workers deliberately avoid importing the orchestration environment's pydantic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

VERSION = "case-diagnosis-framework-preprocessing-1"


def _sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def _rows(p): return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def _write(p, value):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def worker(framework, package, processor_path, scratch, batch_size):
    import torch
    from PIL import Image
    from .framework_validation import (_load_processor, _prepare_batches, _trl_check, _factory_check, _check_batch,
        _synthetic_package, _check_order, _versions, _processor_hashes)
    from .localization_framework import configure_localization_profile, reference_pixels, validate_pixel_identity

    torch.set_num_threads(2)
    processor = _load_processor(processor_path)
    rows = _rows(package / "accepted.jsonl")
    if not rows:
        raise ValueError("No actual diagnosis records to preprocess")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    package = package.resolve()
    view = scratch / "all-splits-loader-only"
    view.mkdir(parents=True)
    image_paths = {}
    profile_cases = []
    for row in rows:
        for relative in row["images"]:
            if relative in image_paths:
                continue
            source = (package / relative).resolve()
            if Path(relative).is_absolute() or not source.is_relative_to(package):
                raise ValueError("Framework image escaped package")
            image_paths[relative] = str(source)
            with Image.open(source) as image:
                if image.getexif().get(274) not in (None, 1):
                    raise ValueError("Unvalidated EXIF transform in diagnosis image")
                width, height = image.size
            profile_cases.append({"geometry": {"original_size": {"width": width, "height": height}}})
    profile = configure_localization_profile(processor, profile_cases)
    profile["task_profile"] = "case-diagnosis-full-image-1"
    selected = []
    (view / framework).mkdir()
    # Pair each adapter row within its original split before rebasing image paths.
    with (view / framework / "train.jsonl").open("w", encoding="utf-8") as stream:
        for split in ("train", "validation", "test"):
            originals = _rows(package / framework / (split + ".jsonl"))
            part = [r for r in rows if r["split"] == split]
            if len(originals) != len(part):
                raise ValueError("Framework split/view count differs")
            for adapter, row in zip(originals, part, strict=True):
                if adapter["images"] != row["images"]:
                    raise ValueError("Framework image order differs from accepted record")
                images = [image_paths[relative] for relative in row["images"]]
                stream.write(json.dumps(adapter | {"images": images}, ensure_ascii=False) + "\n")
            selected.extend(part)
    if len(selected) != len(rows):
        raise ValueError("Unrecognized split in accepted records")
    _write(view / "dataset_info.json", {"medical_vqa_train": {
        "file_name": "llamafactory/train.jsonl", "formatting": "sharegpt",
        "columns": {"messages": "conversations", "images": "images"},
        "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "gpt"}}})
    checker = _trl_check if framework == "trl" else lambda p, proc, n, **kw: _factory_check(p, proc, n, scratch, **kw)
    collate = _prepare_batches(framework, view, processor, len(selected), scratch)
    batches, supervised_tokens = [], 0
    for start in range(0, len(selected), batch_size):
        part = selected[start:start + batch_size]
        batch, expected, image_count = collate(len(part), offset=start)
        checked = _check_batch(batch, expected, processor, image_count)
        paths = [package / p for r in part for p in r["images"]]
        if checked["samples"] != len(part) or checked["images"] != len(paths):
            raise ValueError("Actual preprocessing dropped or duplicated rows/images")
        pixels = batch["pixel_values"].detach().cpu().numpy()
        if len(pixels) != len(paths):
            raise ValueError("Image tensor order/count differs")
        image_hashes = {path: _sha(path) for path in dict.fromkeys(paths)}
        image_checks = [dict(image_sha256=image_hashes[path], **validate_pixel_identity(actual,
            reference_pixels(path, processor.image_processor))) for actual, path in zip(pixels, paths, strict=True)]
        per_row = [{"sample_id": r["id"], "case_id": r["case_id"], "original_split": r["split"],
                    "input_view": r["input_view"], "image_sha256": [image_hashes[package / p] for p in r["images"]],
                    "answer_tokens": len(expected[i][1])} for i, r in enumerate(part)]
        supervised_tokens += sum(r["answer_tokens"] for r in per_row)
        batches.append({"start": start, "stop": start + len(part), **checked,
                        "rows": per_row, "image_checks": image_checks})
        del batch, pixels
    synthetic = _synthetic_package(scratch / "synthetic-only")
    batch, expected, count = checker(synthetic, processor, 3)
    _check_batch(batch, expected, processor, count); _check_order(batch)
    controls = {}
    wrong_order = dict(batch)
    wrong_order["pixel_values"] = batch["pixel_values"].flip(0)
    try:
        _check_order(wrong_order)
    except (ValueError, AssertionError): controls["image_order"] = True
    else: raise ValueError("Image-order negative control did not fail")
    bad = dict(batch); bad["labels"] = batch["labels"].clone()
    bad["labels"][0, 0] = batch["input_ids"][0, 0]
    try:
        _check_batch(bad, expected, processor, count)
    except ValueError: controls["prompt_supervision"] = True
    else: raise ValueError("Prompt-supervision negative control did not fail")
    kwargs = {"max_length": 8} if framework == "trl" else {"cutoff_len": 8}
    truncated = checker(synthetic, processor, 3, **kwargs)
    try:
        _check_batch(truncated[0], truncated[1], processor, truncated[2])
    except ValueError as exc:
        if "truncation" not in str(exc): raise
        controls["truncation"] = True
    else: raise ValueError("Truncation negative control did not fail")
    return {"version": VERSION, "status": "passed", "framework": framework, "versions": _versions(),
        "samples": len(selected), "case_groups": len({r["case_id"] for r in selected}),
        "batches": batches, "answer_tokens": supervised_tokens, "controls": controls,
        "profile": profile, "processor_sha256": _processor_hashes(processor_path),
        "original_splits_preserved": True, "loader_view_is_training_data": False,
        "model_weights_loaded": False, "training_started": False}


def verify_diagnosis_frameworks(package, processor, output, trl_python, llamafactory_python,
                                batch_size=4, timeout=1800):
    from .case_diagnosis import verify_diagnosis_export
    from .framework_validation import _processor_hashes
    package, processor, output = [Path(p).resolve() for p in (package, processor, output)]
    verification = verify_diagnosis_export(package)
    if verification["samples"] == 0:
        raise ValueError("Empty diagnosis package cannot pass framework preprocessing")
    if output == package or output.is_relative_to(package) or batch_size < 1:
        raise ValueError("Framework output must be outside package with positive batch size")
    # Preserve the virtualenv entry path; resolving its symlink loses pyvenv.cfg.
    paths = {"trl": str(Path(trl_python).absolute()), "llamafactory": str(Path(llamafactory_python).absolute())}
    pins = {"version": VERSION, "package_manifest_sha256": _sha(package / "manifest.json"),
        "processor": str(processor), "processor_files": _processor_hashes(processor), "interpreters": paths,
        "interpreter_sha256": {k: _sha(v) for k, v in paths.items()}, "batch_size": batch_size,
        "implementation": {name: _sha(Path(__file__).with_name(name)) for name in (
            "diagnosis_framework.py", "framework_validation.py", "localization_framework.py", "case_diagnosis.py",
            "diagnosis_sources.py")}}
    if output.exists():
        result = json.loads((output / "report.json").read_text())
        if result["input_pins"] != pins:
            raise ValueError("Saved preprocessing input/implementation identity differs")
        for name, checksum in result["artifacts"].items():
            if _sha(output / name) != checksum:
                raise ValueError("Saved preprocessing artifact differs")
        return result
    output.mkdir(parents=True)
    result = {"version": VERSION, "input_pins": pins, "frameworks": {}, "training_started": False,
              "all_splits_and_input_views_checked": True, "evaluation_rows_promoted_to_training": False}
    start = time.monotonic()
    for framework, interpreter in paths.items():
        report = output / (framework + ".json")
        with tempfile.TemporaryDirectory(prefix="diagnosis-preprocess-") as directory:
            command = [interpreter, "-m", "finetune_data_lab.diagnosis_framework", "--worker", framework,
                "--package", str(package), "--processor", str(processor), "--scratch", directory,
                "--output", str(report), "--batch-size", str(batch_size)]
            env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]),
                PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                HF_DATASETS_CACHE=directory + "/datasets", XDG_CACHE_HOME=directory + "/cache")
            try:
                completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout, env=env)
                (output / (framework + ".log")).write_text(completed.stdout + completed.stderr)
                value = json.loads(report.read_text()) if report.exists() else {"status": "failed", "reason": "worker_missing_report"}
                if completed.returncode: value["status"] = "failed"
                value["worker_exit_code"] = completed.returncode
            except (subprocess.TimeoutExpired, OSError) as exc:
                value = {"status": "failed", "reason": type(exc).__name__}
                (output / (framework + ".log")).write_text(type(exc).__name__ + "\n")
            _write(report, value); result["frameworks"][framework] = value
    result["status"] = "passed" if all(v["status"] == "passed" for v in result["frameworks"].values()) else "partial"
    result["elapsed_seconds"] = time.monotonic() - start
    result["artifacts"] = {p.name: _sha(p) for p in output.iterdir() if p.is_file()}
    _write(output / "report.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("trl", "llamafactory"))
    for name in ("package", "processor", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--trl-python", type=Path)
    parser.add_argument("--llamafactory-python", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.worker:
        try:
            result = worker(args.worker, args.package, args.processor, args.scratch, args.batch_size)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            result = {"status": "failed", "reason": type(exc).__name__ + ": " + str(exc), "training_started": False}
        _write(args.output, result)
    else:
        result = verify_diagnosis_frameworks(args.package, args.processor, args.output,
                                            args.trl_python, args.llamafactory_python, args.batch_size)
    print(json.dumps({"status": result["status"], "training_started": False}))
    return 0 if result["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
