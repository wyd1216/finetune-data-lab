"""Model-free schema-7 checks inside the pinned training-framework workers.

This module intentionally has no project-model or orchestration dependencies.
Every image, including a source-defined no-target image, must preserve original
JPEG identity and the independently checked whole-image preprocessing profile.
Only localized references have annotation receipts or coordinate geometry.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

from .localization_framework import (
    TARGET_SIZE, configure_localization_profile, reference_pixels,
    validate_localization_box, validate_pixel_identity,
)

PROFILE_VERSION = "medgemma-whole-image-source-detection-1"


def _json(raw):
    def unique(pairs):
        value = {}
        for key, child in pairs:
            if key in value:
                raise ValueError("duplicate detection framework JSON field")
            value[key] = child
        return value
    def reject(value):
        raise ValueError("nonfinite detection framework JSON")
    def finite(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("nonfinite detection framework JSON")
        return number
    try:
        return json.loads(raw, object_pairs_hook=unique, parse_constant=reject, parse_float=finite)
    except (RecursionError, OverflowError):
        raise ValueError("detection framework JSON exceeds parser limits") from None


def _rows(path):
    values = [_json(line) for line in path.read_bytes().splitlines() if line.strip()]
    if any(type(value) is not dict for value in values):
        raise ValueError("detection framework rows must be JSON objects")
    return values


def _contained(root, relative):
    if (type(relative) is not str or not relative or PurePosixPath(relative).is_absolute()
            or "\\" in relative or ":" in relative
            or any(part in ("", ".", "..") for part in relative.split("/"))):
        raise ValueError("unsafe detection framework input path")
    path = root / relative
    for current in (path, *path.parents):
        if current == root:
            break
        if current.is_symlink():
            raise ValueError("detection framework input must not be a symlink")
    if not path.resolve(strict=True).is_relative_to(root) or not path.is_file():
        raise ValueError("detection framework input is not a contained file")
    return path


def _unique_ids(rows, kind):
    result = {}
    for row in rows:
        identity = row.get("id")
        if type(identity) is not str or not identity or identity in result:
            raise ValueError("invalid or duplicate detection " + kind + " id")
        result[identity] = row
    return result


def _adapter(sample, framework):
    paths = [image["path"] for image in sample["images"]]
    question, answer = sample["qa"]["question"], sample["qa"]["answer"]
    if framework == "trl":
        return {"prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}],
            "completion": [{"role": "assistant", "content": [{"type": "text", "text": answer}]}], "images": paths}
    return {"conversations": [{"from": "human", "value": "<image>" + question},
        {"from": "gpt", "value": answer}], "images": paths}


def load_detection_cases(package, framework, limit):
    """Bind exported order, complete JSON answers, original JPEGs and boxes."""
    from PIL import Image
    from .source_detection import parse_detection_answer

    package = Path(package).resolve(strict=True)
    if framework not in ("trl", "llamafactory") or type(limit) is not int or limit < 1:
        raise ValueError("detection requires a supported framework and positive integer limit")
    manifest = _json(_contained(package, "manifest.json").read_bytes())
    if (type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 7
            or manifest.get("metadata", {}).get("supervision_mode") != "source_detection"):
        raise ValueError("schema 7 requires source_detection acceptance")
    sources = _unique_ids(_rows(_contained(package, "sources.jsonl")), "source")
    accepted = _rows(_contained(package, "accepted.jsonl"))
    _unique_ids(accepted, "sample")
    by_image = {}
    for sample in accepted:
        images = sample.get("images")
        if (sample.get("split") != "train" or type(images) is not list or len(images) != 1
                or type(images[0]) is not dict or type(images[0].get("path")) is not str):
            raise ValueError("detection requires one original image per train-only sample")
        key = images[0]["path"]
        if key in by_image:
            raise ValueError("detection framework requires unique one-image training samples")
        by_image[key] = sample
    adapters = _rows(_contained(package, framework + "/train.jsonl"))
    if not adapters or len(adapters) != len(accepted):
        raise ValueError("detection adapter/source sample count mismatch or empty training split")
    associated, selected = set(), []
    for adapter in adapters:
        paths = adapter.get("images")
        if type(paths) is not list or len(paths) != 1 or type(paths[0]) is not str:
            raise ValueError("detection adapter requires one image")
        sample = by_image.get(paths[0])
        if sample is None or sample["id"] in associated:
            raise ValueError("detection adapter/source image association mismatch")
        associated.add(sample["id"])
        if adapter != _adapter(sample, framework):
            raise ValueError("detection adapter changed image/question/complete source answer")
        selected.append(sample)

    result = []
    for sample in selected[:limit]:
        answer = parse_detection_answer(sample["qa"]["answer"], allow_abstain=False)
        state = answer["state"]
        record = sources.get(sample.get("evidence_id"))
        if record is None or record.get("images") != sample["images"]:
            raise ValueError("detection sample/source image association mismatch")
        image_path = _contained(package, sample["images"][0]["path"])
        image_sha = hashlib.sha256(image_path.read_bytes()).hexdigest()
        if image_sha != sample["images"][0].get("sha256"):
            raise ValueError("detection original JPEG hash mismatch")
        with Image.open(image_path) as image:
            orientation = image.getexif().get(274)
            if (image.format != "JPEG" or orientation not in (None, 1)
                    or orientation is not None and type(orientation) is not int):
                raise ValueError("detection requires an unrotated original JPEG")
            width, height = image.size
        metadata = record.get("metadata", {})
        info = metadata.get("image_integrity")
        if (type(info) is not list or len(info) != 1 or type(info[0]) is not dict
                or type(info[0].get("width")) is not int or type(info[0].get("height")) is not int
                or info[0]["width"] != width or info[0]["height"] != height):
            raise ValueError("detection decoded source image dimensions disagree")
        supervision = sample.get("supervision", {})
        if (supervision.get("kind") != "source_detection"
                or supervision.get("reference_state") != ("present" if state == "localized" else "absent")):
            raise ValueError("detection sample requires source_detection supervision")
        geometry = {"original_size": {"width": width, "height": height}, "processed_size": dict(TARGET_SIZE)}
        case = {"sample_id": sample["id"], "state": state, "image_path": image_path,
            "image_sha256": image_sha, "geometry": geometry}
        if state == "localized":
            annotation_info = metadata.get("localization_annotation")
            receipt = supervision.get("geometry_receipt")
            if type(annotation_info) is not dict or type(receipt) is not dict:
                raise ValueError("localized detection requires original annotation and geometry receipt")
            annotation_raw = _contained(package, annotation_info.get("path")).read_bytes()
            annotation_sha = hashlib.sha256(annotation_raw).hexdigest()
            if (annotation_sha != annotation_info.get("sha256") or annotation_sha != receipt.get("annotation_sha256")
                    or annotation_sha != supervision.get("annotation_sha256")):
                raise ValueError("detection original annotation identity mismatch")
            annotation = _json(annotation_raw)
            geometry = validate_localization_box(receipt, annotation, width, height,
                json.dumps(answer["bbox"], separators=(",", ":")))
            case.update(geometry=geometry, annotation_sha256=annotation_sha)
        elif state == "no_target":
            if ("localization_annotation" in metadata
                    or any(key in supervision for key in ("bbox", "geometry_receipt", "geometry_receipt_sha256", "annotation_sha256"))):
                raise ValueError("no_target detection must not include a box, annotation or geometry receipt")
        else:
            raise ValueError("detection training must not contain abstention supervision")
        result.append(case)
    return result


def configure_detection_profile(processor, cases):
    """Apply the same strict whole-image spatial profile to both target states."""
    if not cases or any(case.get("state") not in ("localized", "no_target") for case in cases):
        raise ValueError("detection profile requires source-grounded training states")
    profile = configure_localization_profile(processor, cases)
    profile["shared_localization_profile_version"] = profile["version"]
    profile["shared_localization_validator_implementation_sha256"] = profile["validator_implementation_sha256"]
    profile["version"] = PROFILE_VERSION
    profile["validator_implementation_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    profile["profile_scope"] = "explicit CPU whole-image profile for localized and source-defined no-target references"
    return profile


def validate_detection_batch(batch, processor, cases, profile):
    """Check independent full-image tensors for every positive and negative row."""
    pixels = batch["pixel_values"].detach().cpu().float().numpy()
    if len(pixels) != len(cases):
        raise ValueError("detection batch must contain exactly one tensor per source image")
    rows = []
    for actual, case in zip(pixels, cases, strict=True):
        expected = reference_pixels(case["image_path"], processor.image_processor)
        checks = validate_pixel_identity(actual, expected)
        row = {"sample_id": case["sample_id"], "state": case["state"], "image_sha256": case["image_sha256"],
            **case["geometry"], **checks, "source_geometry_verified": case["state"] == "localized"}
        if case["state"] == "localized":
            row["annotation_sha256"] = case["annotation_sha256"]
        rows.append(row)
    counts = Counter(row["state"] for row in rows)
    return {"status": "passed", "profile": profile, "samples": len(rows),
        "state_counts": {"localized": counts["localized"], "no_target": counts["no_target"]},
        "abstain_supervision": 0, "all_image_pixel_checks": len(rows),
        "positive_source_geometry_checks": counts["localized"], "rows": rows,
        "medical_annotation_accuracy": "not_established", "training_utility": "not_evaluated"}
