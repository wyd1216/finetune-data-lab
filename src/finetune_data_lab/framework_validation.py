"""Optional, model-free acceptance through real TRL and LLaMA-Factory batches.

Workers run in separate pinned environments; importing this module does not
require either framework or torch. This checks preprocessing, never training.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _versions() -> dict:
    result = {"python": sys.version.split()[0]}
    for package in ("torch", "transformers", "trl", "llamafactory", "datasets", "Pillow", "tokenizers"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return result


def _processor_hashes(processor_path: Path) -> dict[str, str]:
    """Pin model-free resources actually usable by the local processor."""
    names = ("config.json", "processor_config.json", "preprocessor_config.json", "tokenizer_config.json",
             "tokenizer.json", "special_tokens_map.json", "added_tokens.json", "chat_template.json",
             "chat_template.jinja", "tokenizer.model", "spiece.model", "sentencepiece.bpe.model",
             "vocab.json", "vocab.txt", "merges.txt")
    return {name: hashlib.sha256((processor_path / name).read_bytes()).hexdigest()
            for name in names if (processor_path / name).is_file()}


def validate_token_rows(ids: list[list[int]], labels: list[list[int]], attention: list[list[int]],
                        expected: list[tuple[list[int], list[int]]], image_token_ids: set[int],
                        eos_token_ids: set[int]) -> dict:
    """Fail on prompt loss, missing answer/image tokens, padding loss or truncation."""
    if not (len(ids) == len(labels) == len(attention) == len(expected)) or not ids:
        raise ValueError("batch/sample count mismatch")
    supervised, padding, image_tokens = 0, 0, 0
    for row, target, mask, (prompt, answer) in zip(ids, labels, attention, expected, strict=True):
        if not (len(row) == len(target) == len(mask)) or any(m not in (0, 1) for m in mask):
            raise ValueError("invalid batch shapes or attention mask")
        valid = [token for token, visible in zip(row, mask) if visible]
        valid_labels = [token for token, visible in zip(target, mask) if visible]
        if valid != prompt + answer:
            raise ValueError("truncation or changed prompt/answer token sequence")
        if valid_labels != [-100] * len(prompt) + answer:
            raise ValueError("prompt/answer supervision boundary mismatch")
        if not answer or not set(answer).intersection(eos_token_ids):
            raise ValueError("answer must retain a supervised end-of-turn token")
        positions = [index for index, token in enumerate(valid) if token in image_token_ids]
        if not positions or any(valid_labels[index] != -100 for index in positions):
            raise ValueError("image tokens missing or unmasked")
        if any(label != -100 for label, visible in zip(target, mask) if not visible):
            raise ValueError("padding contributes to loss")
        supervised += len(answer)
        padding += mask.count(0)
        image_tokens += len(positions)
    return {"samples": len(ids), "supervised_tokens": supervised, "padding_tokens": padding,
            "image_tokens": image_tokens, "prompt_mask_verified": True,
            "answer_boundary_verified": True, "image_mask_verified": True,
            "padding_mask_verified": True, "no_truncation": True}


def _special_ids(processor) -> tuple[set[int], set[int]]:
    tokenizer = processor.tokenizer
    vocab = tokenizer.get_vocab()
    image = {vocab[token] for token in ("<image_soft_token>", "<start_of_image>", "<end_of_image>")
             if token in vocab}
    end = {vocab[token] for token in ("<end_of_turn>", "<eos>") if token in vocab}
    if not image or not end:
        raise ValueError("expected MedGemma image and end-of-turn tokens")
    return image, end


def _check_batch(batch, expected, processor, image_count: int) -> dict:
    result = validate_token_rows(batch["input_ids"].tolist(), batch["labels"].tolist(),
                                 batch["attention_mask"].tolist(), expected, *_special_ids(processor))
    pixels = batch.get("pixel_values")
    if pixels is None or not pixels.numel() or pixels.shape[0] != image_count:
        raise ValueError("pixel values do not represent every supplied image (pan-and-scan disabled)")
    result.update(images=image_count, pixel_values_shape=list(pixels.shape))
    return result


def _load_processor(path: Path):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(path), local_files_only=True)
    processor.tokenizer.padding_side = "right"
    # A deterministic, documented validation profile, with one tensor per image.
    processor.image_processor.do_pan_and_scan = False
    processor.image_do_pan_and_scan = False
    return processor


def _synthetic_package(root: Path) -> Path:
    """Clearly synthetic fixtures exercise image ordering and variable padding."""
    from PIL import Image

    root.mkdir(parents=True)
    paths = []
    for name, color in (("red", (255, 0, 0)), ("blue", (0, 0, 255))):
        path = root / f"{name}.png"
        Image.new("RGB", (96, 96), color).save(path)
        paths.append(path.name)
    examples = [
        (paths, "Which colors appear in the first and second image?", "Red first, blue second."),
        (list(reversed(paths)), "Which colors appear in the first and second image?", "Blue first, red second."),
        ([paths[0]], "Which color?", "Red."),
    ]
    trl, factory = [], []
    for images, question, answer in examples:
        trl.append({"prompt": [{"role": "user", "content": [
            *[{"type": "image"} for _ in images], {"type": "text", "text": question}]}],
                    "completion": [{"role": "assistant", "content": [{"type": "text", "text": answer}]}],
                    "images": images})
        factory.append({"conversations": [{"from": "human", "value": "<image>" * len(images) + question},
                                           {"from": "gpt", "value": answer}], "images": images})
    for name, rows in (("trl", trl), ("llamafactory", factory)):
        (root / name).mkdir()
        (root / name / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    _write(root / "dataset_info.json", {"medical_vqa_train": {
        "file_name": "llamafactory/train.jsonl", "formatting": "sharegpt",
        "columns": {"messages": "conversations", "images": "images"},
        "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "gpt"}}})
    return root


def _check_order(batch) -> None:
    import torch

    pixels = batch["pixel_values"]
    # Synthetic rows have AB, BA, A; both position and identity must survive.
    if pixels.shape[0] != 5 or torch.equal(pixels[0], pixels[1]):
        raise ValueError("synthetic images were dropped or collapsed")
    if not (torch.equal(pixels[0], pixels[3]) and torch.equal(pixels[1], pixels[2])
            and torch.equal(pixels[0], pixels[4])):
        raise ValueError("multi-image order was changed")


def _read_trl_rows(path: Path) -> list[dict]:
    parsed = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"Malformed JSONL at trl/train.jsonl:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"TRL JSONL row must be an object at line {line_number}")
            parsed.append(row)
    return parsed


def _resolve_trl_image(package: Path, package_resolved: Path, item: object) -> Path:
    if not isinstance(item, str) or not item or "\x00" in item:
        raise ValueError("TRL image path must be a non-empty string")
    candidate = Path(item)
    if candidate.is_absolute():
        resolved = candidate.resolve(strict=True)
        if not resolved.is_file():
            raise ValueError("TRL image path does not refer to a regular file")
        return resolved
    if ".." in candidate.parts or "\\" in item:
        raise ValueError("TRL relative image path must not traverse outside package")
    current = package
    for part in candidate.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("TRL relative image path must not traverse symlinks")
    resolved = current.resolve(strict=True)
    if not resolved.is_relative_to(package_resolved) or not resolved.is_file():
        raise ValueError("TRL relative image path escapes package or is missing")
    return resolved


def _trl_batches(package: Path, processor, max_length=None):
    import pyarrow as pa
    from datasets import Dataset, DatasetInfo, Features, Sequence
    from datasets import Image as DatasetImage
    from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling

    # Keep workers independent of the orchestration environment's pydantic.
    # The parent verifies the complete immutable package before starting them.
    package = Path(package)
    trl_dir = package / "trl"
    jsonl_path = trl_dir / "train.jsonl"
    if package.is_symlink() or trl_dir.is_symlink() or jsonl_path.is_symlink():
        raise ValueError("trl/train.jsonl must not traverse symlinks")
    package_resolved = package.resolve(strict=True)
    if not jsonl_path.is_file() or not jsonl_path.resolve(strict=True).is_relative_to(package_resolved):
        raise ValueError("trl/train.jsonl is missing or escapes package")
    raw_rows = _read_trl_rows(jsonl_path)
    images = Sequence(DatasetImage())
    storage = Features({"images": images}).arrow_schema.field("images").type
    paths = []
    for row in raw_rows:
        row_images = row.get("images")
        if not isinstance(row_images, list):
            raise ValueError("TRL row requires an 'images' list")
        paths.append([{"path": str(_resolve_trl_image(package, package_resolved, item))} for item in row_images])
    column = pa.array(paths, type=storage)
    keys = list(dict.fromkeys(key for row in raw_rows for key in row))
    if "images" not in keys:
        keys.append("images")
    table = pa.table({key: column if key == "images" else [row.get(key) for row in raw_rows] for key in keys})
    features = Features.from_arrow_schema(table.schema)
    features["images"] = images
    data = Dataset(table, info=DatasetInfo(features=features))
    collator = DataCollatorForVisionLanguageModeling(processor=processor, max_length=max_length,
                                                    completion_only_loss=True)
    def collate(limit, offset=0):
        rows = [data[i] for i in range(offset, min(len(data), offset + limit))]
        return _trl_batch(rows, processor, collator)
    return collate


def _trl_batch(rows, processor, collator):
    expected = []
    for row in rows:
        prompt = processor.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
        full = processor.apply_chat_template(row["prompt"] + row["completion"], tokenize=False,
                                             add_generation_prompt=False)
        if not full.startswith(prompt):
            raise ValueError("inference prompt is not a prefix of training conversation")
        prompt_ids = processor(images=[row["images"]], text=[prompt], return_tensors="pt",
                               add_special_tokens=False)["input_ids"][0].tolist()
        answer_ids = processor(text=[full[len(prompt):]], return_tensors="pt",
                               add_special_tokens=False)["input_ids"][0].tolist()
        expected.append((prompt_ids, answer_ids))
    batch = collator(copy.deepcopy(rows))
    return batch, expected, sum(len(row["images"]) for row in rows)


def _trl_check(package: Path, processor, limit: int, max_length=None, offset: int = 0):
    return _trl_batches(package, processor, max_length)(limit, offset)


def _factory_batches(package: Path, processor, limit: int, scratch: Path, cutoff_len=131072):
    from llamafactory.data import get_dataset, get_template_and_fix_tokenizer, SFTDataCollatorWith4DAttentionMask
    from llamafactory.hparams import ModelArguments, DataArguments
    from transformers import Seq2SeqTrainingArguments

    data_args = DataArguments(dataset="medical_vqa_train", dataset_dir=str(package), media_dir=str(package),
                              template="gemma3", cutoff_len=cutoff_len, max_samples=limit,
                              overwrite_cache=True, preprocessing_num_workers=None, train_on_prompt=False)
    model_args = ModelArguments(model_name_or_path="local-processor-only", cache_dir=str(scratch / "hf"))
    training_args = Seq2SeqTrainingArguments(output_dir=str(scratch / "unused-trainer-output"),
                                             use_cpu=True, report_to=[], do_train=True,
                                             dataloader_pin_memory=False, log_level="error")
    template = get_template_and_fix_tokenizer(processor.tokenizer, data_args)
    data = get_dataset(template, model_args, data_args, training_args, "sft", processor.tokenizer,
                       processor)["train_dataset"]
    raw = [json.loads(line) for line in (package / "llamafactory/train.jsonl").read_text().splitlines()
           if line.strip()][:limit]
    if len(data) != len(raw):
        raise ValueError("LLaMA-Factory loader dropped or duplicated examples")
    collator = SFTDataCollatorWith4DAttentionMask(tokenizer=processor.tokenizer, processor=processor,
                                                 template=template, model=None, padding=True,
                                                 label_pad_token_id=-100)
    def collate(limit, offset=0):
        stop = min(len(data), offset + limit)
        rows = [data[i] for i in range(offset, stop)]
        return _factory_batch(rows, raw[offset:stop], package, processor, template, collator)
    return collate


def _factory_batch(rows, raw, package, processor, template, collator):
    expected = []
    for row in raw:
        messages = [{"role": {"human": "user", "gpt": "assistant"}[turn["from"]],
                     "content": turn["value"]} for turn in row["conversations"]]
        images = [str(package / item) for item in row["images"]]
        messages = template.mm_plugin.process_messages(messages, images, [], [], processor)
        turns = template.encode_multiturn(processor.tokenizer, messages)
        if len(turns) != 1 or template.efficient_eos:
            raise ValueError("validation requires the current single-turn Gemma3 export")
        expected.append(turns[0])
    batch = collator(copy.deepcopy(rows))
    return batch, expected, sum(len(row["images"]) for row in raw)


def _factory_check(package: Path, processor, limit: int, scratch: Path, cutoff_len=131072, offset: int = 0):
    return _factory_batches(package, processor, offset + limit, scratch, cutoff_len)(limit, offset)


def _prepare_batches(framework, package, processor, limit, scratch):
    if framework == "trl":
        return _trl_batches(package, processor)
    if framework == "llamafactory":
        return _factory_batches(package, processor, limit, scratch)
    raise ValueError(f"Unknown preprocessing framework: {framework}")


def _batched_real_export(checker, package, processor, max_samples, batch_size,
                         localization_cases=None, localization_profile=None,
                         detection_cases=None, detection_profile=None, *, framework, findings_cases=None,
                         adapter_scratch=None, start_index=0):
    """Collate bounded original-order ranges with one profile for all selected rows.

    Scaled RRG shards prepare one real loader view and collate the requested ranges.
    No image tensors from completed batches are retained in the aggregate.
    """
    adapter = package / framework / "train.jsonl"
    raw_rows = [json.loads(line) for line in adapter.read_text().splitlines() if line.strip()]
    selected = raw_rows[start_index:start_index + max_samples]
    if not selected:
        raise ValueError("cannot batch an empty training selection")
    cases = detection_cases if detection_cases is not None else localization_cases
    if cases is not None and len(cases) != len(selected):
        raise ValueError("framework cases do not cover the complete selected adapter range")
    if findings_cases is not None and len(findings_cases) != len(selected):
        raise ValueError("findings cases do not cover the complete selected adapter range")
    if adapter_scratch is not None:
        # Only this worker's selected shard enters the loader, in export order.
        view = adapter_scratch / "selection"
        (view / framework).mkdir(parents=True)
        (view / "dataset_info.json").write_bytes((package / "dataset_info.json").read_bytes())
        with (view / framework / "train.jsonl").open("w", encoding="utf-8") as stream:
            for row in selected:
                images = [str((package / image).absolute()) for image in row["images"]]
                stream.write(json.dumps(row | {"images": images}, ensure_ascii=False) + "\n")
        collate = _prepare_batches(framework, view, processor, len(selected), adapter_scratch)
    batches = []
    for start in range(0, len(selected), batch_size):
        stop = min(start + batch_size, len(selected))
        if adapter_scratch is None:
            original = checker(package, processor, stop - start, offset=start_index + start)
        else:
            original = collate(stop - start, offset=start)
        result = _check_batch(original[0], original[1], processor, original[2])
        if (result["samples"] != stop - start
                or result["images"] != sum(len(row["images"]) for row in selected[start:stop])):
            raise ValueError("framework batch dropped or duplicated selected adapter rows")
        if localization_cases is not None:
            from .localization_framework import validate_localization_batch
            result["localization_geometry"] = validate_localization_batch(
                original[0], processor, localization_cases[start:stop], localization_profile)
        if detection_cases is not None:
            from .detection_framework import validate_detection_batch
            result["source_detection"] = validate_detection_batch(
                original[0], processor, detection_cases[start:stop], detection_profile)
        if findings_cases is not None:
            from .localization_framework import reference_pixels, validate_pixel_identity
            for case, pixels in zip(findings_cases[start:stop], original[0]["pixel_values"], strict=True):
                validate_pixel_identity(pixels, reference_pixels(case["image_path"], processor.image_processor))
            result["whole_image_pixel_checks"] = stop - start
        batches.append({"start": start, "stop": stop, "range_convention": "zero-based half-open",
            "adapter_rows_sha256": hashlib.sha256(json.dumps(selected[start:stop], sort_keys=True,
                separators=(",", ":"), ensure_ascii=False).encode()).hexdigest(), **result})
        del original
    report = _merge_real_batches(batches, len(selected), batch_size, cases)
    if findings_cases is not None:
        report["whole_image_pixel_checks"] = sum(b["whole_image_pixel_checks"] for b in batches)
    return report


def _findings_cases(package, framework, limit, start_index=0):
    from .localization_framework import _contained, _rows

    evidence = {r["image"]: r["image_identity"] for r in _rows(package / "evidence.jsonl") if r["status"] == "eligible"}
    cases = []
    for row in _rows(package / framework / "train.jsonl")[start_index:start_index + limit]:
        image, = row["images"]
        info = evidence[image]
        cases.append({"image_path": _contained(package, image),
                      "geometry": {"original_size": {"width": info["width"], "height": info["height"]}}})
    return cases


def _merge_real_batches(batches, selected_count, batch_size, cases=None):
    """Reject incomplete ranges and merge only completed, verified batches."""
    position = 0
    flags = ("prompt_mask_verified", "answer_boundary_verified", "image_mask_verified",
             "padding_mask_verified", "no_truncation")
    for row in batches:
        if (row["start"] != position or row["stop"] <= position
                or row["stop"] - row["start"] != row["samples"]
                or row["samples"] > batch_size or any(row.get(flag) is not True for flag in flags)):
            raise ValueError("framework batches contain missing, overlapping or failed ranges")
        position = row["stop"]
    if not batches or position != selected_count:
        raise ValueError("framework batches do not cover every selected adapter row")
    result = {key: sum(row[key] for row in batches)
        for key in ("samples", "supervised_tokens", "padding_tokens", "image_tokens", "images")}
    result.update({flag: True for flag in flags})
    result.update(batch_size=batch_size, batch_count=len(batches), batches=batches,
        selection_order="unchanged original framework train.jsonl order",
        all_selected_rows_covered=True,
        pixel_values_shapes=[row["pixel_values_shape"] for row in batches],
        aggregation="sums of verified batch counts; no combined image tensor allocated")
    for key in ("localization_geometry", "source_detection"):
        if not any(key in row for row in batches):
            continue
        reports = [row.get(key) for row in batches]
        if any(report is None or report.get("status") != "passed" for report in reports):
            raise ValueError("framework batch geometry or pixel validation incomplete")
        first = reports[0]
        if any(report.get("profile") != first.get("profile") for report in reports):
            raise ValueError("framework batches changed the full-selection preprocessing profile")
        rows = [row for report in reports for row in report["rows"]]
        expected_ids = [case["sample_id"] for case in cases] if cases is not None else []
        if ([row["sample_id"] for row in rows] != expected_ids
                or len(set(expected_ids)) != selected_count
                or any(report["samples"] != batch["samples"] for report, batch in zip(reports, batches))):
            raise ValueError("framework batch geometry rows do not cover selected samples exactly once")
        merged = {**first, "samples": len(rows), "rows": rows}
        if key == "source_detection":
            merged.update(state_counts={state: sum(report["state_counts"][state] for report in reports)
                for state in ("localized", "no_target")},
                abstain_supervision=sum(report["abstain_supervision"] for report in reports),
                all_image_pixel_checks=sum(report["all_image_pixel_checks"] for report in reports),
                positive_source_geometry_checks=sum(report["positive_source_geometry_checks"] for report in reports))
        result[key] = merged
    return result


def run_worker(framework: str, package: Path, processor_path: Path, max_samples: int, scratch: Path,
               batch_size: int | None = None, start_index: int = 0) -> dict:
    import torch

    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("batch_size must be a positive integer when specified")
    package, processor_path, scratch = (Path(path).resolve() for path in (package, processor_path, scratch))
    torch.set_num_threads(2)
    processor = _load_processor(processor_path)
    manifest = json.loads((package / "manifest.json").read_text())
    localization_cases = None
    localization_profile = None
    detection_cases = None
    detection_profile = None
    findings_cases = None
    findings_profile = None
    adapter_scratch = None
    if manifest.get("schema_version") == 6:
        from .localization_framework import load_localization_cases, configure_localization_profile
        if manifest.get("metadata", {}).get("supervision_mode") != "source_localization":
            raise ValueError("schema 6 requires source-localization geometry acceptance")
        localization_cases = load_localization_cases(package, framework, max_samples)
        localization_profile = configure_localization_profile(processor, localization_cases)
    elif manifest.get("schema_version") == 7:
        from .detection_framework import load_detection_cases, configure_detection_profile
        if manifest.get("metadata", {}).get("supervision_mode") != "source_detection":
            raise ValueError("schema 7 requires source-detection acceptance")
        detection_cases = load_detection_cases(package, framework, max_samples)
        detection_profile = configure_detection_profile(processor, detection_cases)
    elif manifest.get("schema_version") in {"btxrd-annotation-findings-1", "btxrd-annotation-report-1",
                                            "btxrd-annotation-report-1000-1", "btxrd-annotation-report-3000-1",
                                            "btxrd-xr-rrg-v2", "btxrd-xr-rrg-v3", "btxrd-xr-ablation-view-1"}:
        from .localization_framework import configure_localization_profile
        findings_cases = _findings_cases(package, framework, max_samples, start_index)
        findings_profile = configure_localization_profile(processor, findings_cases)
        batch_size = batch_size or 8
        if manifest["schema_version"] in {"btxrd-annotation-report-1000-1", "btxrd-annotation-report-3000-1",
                                           "btxrd-xr-rrg-v2", "btxrd-xr-rrg-v3", "btxrd-xr-ablation-view-1"}:
            adapter_scratch = scratch / "adapter-batches"
    if start_index < 0 or (start_index and adapter_scratch is None):
        raise ValueError("Nonzero start index requires a supported scaled findings package")
    fixtures = _synthetic_package(scratch / "synthetic-only")
    checker = _trl_check if framework == "trl" else lambda p, proc, n, **kw: _factory_check(
        p, proc, n, scratch, **kw)
    if batch_size is not None:
        original_result = _batched_real_export(checker, package, processor, max_samples, batch_size,
            localization_cases, localization_profile, detection_cases, detection_profile, framework=framework,
            findings_cases=findings_cases, adapter_scratch=adapter_scratch, start_index=start_index)
    else:
        original = checker(package, processor, max_samples)
        original_result = _check_batch(original[0], original[1], processor, original[2])
    if batch_size is None and localization_cases is not None:
        from .localization_framework import validate_localization_batch
        original_result["localization_geometry"] = validate_localization_batch(
            original[0], processor, localization_cases, localization_profile)
    if batch_size is None and detection_cases is not None:
        from .detection_framework import validate_detection_batch
        original_result["source_detection"] = validate_detection_batch(
            original[0], processor, detection_cases, detection_profile)
    synthetic = checker(fixtures, processor, 3)
    synthetic_result = _check_batch(synthetic[0], synthetic[1], processor, synthetic[2])
    _check_order(synthetic[0])
    if synthetic_result["padding_tokens"] == 0:
        raise ValueError("synthetic batch did not exercise padding")
    # Exercise framework truncation, then prove our full-sequence gate rejects it.
    kwargs = {"max_length": 8} if framework == "trl" else {"cutoff_len": 8}
    truncated = checker(fixtures, processor, 3, **kwargs)
    try:
        _check_batch(truncated[0], truncated[1], processor, truncated[2])
    except ValueError as exc:
        if "truncation" not in str(exc):
            raise
        truncation = {"detected": True, "limit": 8, "reason": str(exc)}
    else:
        raise ValueError("unsafe truncation was not detected")
    hashes = _processor_hashes(processor_path)
    if findings_profile is not None:
        original_result["whole_image_profile"] = findings_profile
    return {"status": "passed", "framework": framework, "versions": _versions(),
            "processor": {"path": str(processor_path), "snapshot_revision": processor_path.name,
                          "configuration_sha256": hashes, "pan_and_scan": False},
            "real_export": original_result, "synthetic_only": {
                **synthetic_result, "multiimage_reversed_order_verified": True},
            "unsafe_truncation": truncation, "model_weights_loaded": False,
            "training_started": False, "scope": "CPU preprocessing and collation only"}


def validate_frameworks(package_root: Path, processor_path: Path, output: Path,
                        trl_python: Path | None = None, llamafactory_python: Path | None = None,
                        max_samples: int = 4, timeout: int = 600, batch_size: int | None = None) -> dict:
    """Run isolated real-framework workers and persist honest partial/failure reports."""
    from .export import verify_export

    package_root, processor_path, output = map(lambda p: Path(p).resolve(),
                                               (package_root, processor_path, output))
    if max_samples < 1 or timeout < 1:
        raise ValueError("max_samples and timeout must be positive")
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("batch_size must be a positive integer when specified")
    if output == package_root or output.is_relative_to(package_root):
        raise ValueError("validation output must be outside the immutable dataset package")
    if not processor_path.is_dir():
        raise ValueError("local processor snapshot does not exist")
    verify_export(package_root)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    manifest = json.loads((package_root / "manifest.json").read_text())
    schema = manifest.get("schema_version")
    frameworks = (("trl", trl_python), ("llamafactory", llamafactory_python))
    sharded = schema in {"btxrd-annotation-report-3000-1", "btxrd-xr-rrg-v2", "btxrd-xr-rrg-v3"}
    count = min(max_samples, manifest["counts"]["train"]) if sharded else max_samples
    if sharded and count < 1:
        raise ValueError("Empty BTXRD training split")
    width = (count + 3) // 4 if sharded else count
    jobs = [(framework, interpreter, start, min(width, count - start))
            for framework, interpreter in frameworks for start in range(0, count, width)]

    def run_framework(job):
        framework, interpreter, offset, limit = job
        name = f"{framework}-{offset:05d}" if sharded else framework
        report = output / f"{name}.json"
        # Each invocation uses a fresh result file, so a stale successful run can
        # never hide a worker timeout, startup failure or dependency failure.
        report.unlink(missing_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"{framework}-preprocess-") as temp:
            command = [str(interpreter or sys.executable), "-m", "finetune_data_lab.framework_validation", "--worker", framework,
                       "--package", str(package_root), "--processor", str(processor_path),
                       "--output", str(report), "--scratch", temp, "--max-samples", str(limit)]
            if offset:
                command.extend(("--start-index", str(offset)))
            if batch_size is not None:
                command.extend(("--batch-size", str(batch_size)))
            env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]),
                       PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                       TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                       HF_DATASETS_CACHE=str(Path(temp) / "datasets"),
                       XDG_CACHE_HOME=str(Path(temp) / "cache"))
            try:
                completed = subprocess.run(command, env=env, capture_output=True, text=True,
                                           timeout=timeout, check=False)
                (output / f"{name}.log").write_text(completed.stdout + completed.stderr)
                if report.exists():
                    value = json.loads(report.read_text())
                else:
                    value = {"status": "failed", "reason": "worker did not write a result"}
                if completed.returncode != 0:
                    value["status"] = "failed"
                value["worker_exit_code"] = completed.returncode
            except (OSError, subprocess.TimeoutExpired) as exc:
                value = {"status": "failed", "reason": str(exc)}
            value["interpreter"] = str(interpreter or sys.executable)
            _write(report, value)
        return (framework, offset), value

    if sharded or schema == "btxrd-annotation-report-1000-1":
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=len(jobs)) as workers:
            parts = dict(workers.map(run_framework, jobs))
    else:
        parts = dict(map(run_framework, jobs))
    results = {}
    for framework, _ in frameworks:
        if not sharded:
            results[framework] = parts[framework, 0]
            continue
        shards = [(start, limit, parts[name, start]) for name, _, start, limit in jobs if name == framework]
        failures = [{"start": start, "limit": limit, "reason": value.get("reason", "worker failed")}
                    for start, limit, value in shards if value["status"] != "passed"]
        if failures:
            results[framework] = {"status": "failed", "failed_ranges": failures}
            _write(output / f"{framework}.json", results[framework])
            continue
        batches = []
        for start, limit, value in shards:
            real = value["real_export"]
            if real["samples"] != limit or real["whole_image_pixel_checks"] != limit:
                raise ValueError("Scaled worker omitted expected rows or image checks")
            batches.extend(dict(b, start=b["start"] + start, stop=b["stop"] + start) for b in real["batches"])
        real = _merge_real_batches(batches, count, batch_size or 8)
        real.update(whole_image_pixel_checks=sum(b["whole_image_pixel_checks"] for b in batches),
                    shard_ranges=[{"start": start, "stop": start + limit} for start, limit, _ in shards],
                    whole_image_profiles=[value["real_export"]["whole_image_profile"] for _, _, value in shards])
        results[framework] = shards[0][2] | {"real_export": real}
        _write(output / f"{framework}.json", results[framework])
    result = {"status": "passed" if all(v["status"] == "passed" for v in results.values()) else "partial",
              "package": str(package_root), "frameworks": results, "elapsed_seconds": time.monotonic() - started,
              "package_manifest_sha256": hashlib.sha256((package_root / "manifest.json").read_bytes()).hexdigest(),
              "training_started": False, "training_benefit_validated": False}
    _write(output / "report.json", result)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--processor", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trl-python", type=Path)
    parser.add_argument("--llamafactory-python", type=Path)
    parser.add_argument("--max-samples", type=int, default=4)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--worker", choices=("trl", "llamafactory"))
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args(argv)
    if args.worker:
        try:
            result = run_worker(args.worker, args.package, args.processor, args.max_samples, args.scratch,
                                batch_size=args.batch_size, start_index=args.start_index)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            result = {"status": "failed", "framework": args.worker, "versions": _versions(),
                      "reason": f"{type(exc).__name__}: {exc}", "training_started": False}
        _write(args.output, result)
    else:
        result = validate_frameworks(args.package, args.processor, args.output, args.trl_python,
                                     args.llamafactory_python, args.max_samples, args.timeout, args.batch_size)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
