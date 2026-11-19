"""Model-free schema-6 geometry checks in the actual framework environments.

This module intentionally imports neither project models nor orchestration
dependencies: workers use their own pinned torch/transformers installations.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path


PROFILE_VERSION = "medgemma-whole-image-localization-1"
TARGET_SIZE = {"height": 896, "width": 896}


def _contained(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("localization framework input is not a contained file")
    return path


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def validate_localization_box(receipt, annotation, width, height, answer):
    """Independently recover rectangle geometry, quantization and resize mapping."""
    if (type(width) is not int or type(height) is not int or min(width, height) < 1
            or receipt.get("image_width") != width or receipt.get("image_height") != height
            or type(annotation.get("imageWidth")) is not int or type(annotation.get("imageHeight")) is not int
            or annotation.get("imageWidth") != width or annotation.get("imageHeight") != height):
        raise ValueError("localization source/receipt/annotation dimensions disagree")
    rectangles = [s for s in annotation.get("shapes", []) if s.get("shape_type") == "rectangle"]
    if len(rectangles) != 1 or len(rectangles[0].get("points", [])) != 2:
        raise ValueError("localization framework requires one source rectangle")
    points = rectangles[0]["points"]
    try:
        if any(type(v) not in (int, float) or not math.isfinite(v) for p in points for v in p):
            raise ValueError("nonfinite or nonnumeric coordinates")
        # Source contract normalizes parsed binary floats, not their rounded
        # decimal spellings. Retain the exact value at floor/ceil boundaries.
        xs, ys = ([Fraction(float(p[axis])) for p in points] for axis in (0, 1))
        box = [min(xs), min(ys), max(xs), max(ys)]
    except (ValueError, TypeError, IndexError, OverflowError):
        raise ValueError("invalid source rectangle coordinates") from None
    if (not 0 <= box[0] < box[2] <= width or not 0 <= box[1] < box[3] <= height):
        raise ValueError("source rectangle outside original continuous image bounds")
    dims = [width, height, width, height]
    normalized = [(math.floor if index < 2 else math.ceil)(value * 1000 / size)
        for index, (value, size) in enumerate(zip(box, dims, strict=True))]
    supplied = json.loads(answer)
    if (not isinstance(supplied, list) or len(supplied) != 4 or any(type(v) is not int for v in supplied)
            or supplied != normalized or receipt.get("normalized_bbox") != normalized):
        raise ValueError("localization answer/receipt does not preserve outward source quantization")
    pixel_box = receipt.get("pixel_bbox")
    if (not isinstance(pixel_box, list) or len(pixel_box) != 4
            or any(not math.isclose(float(value), float(expected), rel_tol=0, abs_tol=1e-9)
                   for value, expected in zip(pixel_box, box, strict=True))):
        raise ValueError("localization pixel rectangle axes or coordinates disagree")
    inverse = [Fraction(value * size, 1000) for value, size in zip(normalized, dims, strict=True)]
    errors = [abs(value - original) for value, original in zip(inverse, box, strict=True)]
    if (any(error >= Fraction(size, 1000) for error, size in zip(errors, dims, strict=True))
            or inverse[0] > box[0] or inverse[1] > box[1] or inverse[2] < box[2] or inverse[3] < box[3]):
        raise ValueError("localization inverse mapping exceeds the outward quantization bound")
    checks = receipt.get("roundtrip_checks", {})
    if (checks.get("outward_coverage") is not True
            or len(checks.get("inverse_pixel_bbox", [])) != 4
            or any(not math.isclose(float(value), float(expected), rel_tol=0, abs_tol=1e-8)
                   for value, expected in zip(checks["inverse_pixel_bbox"], inverse, strict=True))):
        raise ValueError("localization receipt inverse geometry disagrees")
    source_resized = [float(value * 896 / size) for value, size in zip(box, dims, strict=True)]
    normalized_resized = [value * 896 / 1000 for value in normalized]
    return {"original_size": {"width": width, "height": height}, "processed_size": TARGET_SIZE,
        "pixel_bbox": [float(v) for v in box], "normalized_bbox": normalized,
        "source_bbox_in_processed_space": source_resized,
        "normalized_bbox_in_processed_space": normalized_resized,
        "processed_edge_error_pixels": [abs(a - b) for a, b in zip(source_resized, normalized_resized, strict=True)],
        "processed_one_unit_error_bound_pixels": [896 / 1000] * 4,
        "inverse_pixel_bbox": [float(v) for v in inverse],
        "absolute_edge_error_pixels": [float(v) for v in errors],
        "one_unit_error_bound_pixels": [size / 1000 for size in dims],
        "affine_xy": {"scale": [896 / width, 896 / height], "translation": [0, 0]},
        "outward_coverage": True, "axes_verified": True, "quantization_verified": True,
        "resized_coordinate_consistency_verified": True}


def load_localization_cases(package, framework, limit):
    """Bind actual adapter order to source JPEGs and original annotation bytes."""
    from PIL import Image

    package = Path(package).resolve()
    sources = {r["id"]: r for r in _rows(package / "sources.jsonl")}
    accepted = [r for r in _rows(package / "accepted.jsonl") if r["split"] == "train"]
    by_image = {tuple(i["path"] for i in r["images"]): r for r in accepted}
    if len(by_image) != len(accepted):
        raise ValueError("localization framework requires unique one-image training samples")
    adapters = _rows(package / framework / "train.jsonl")[:limit]
    if not adapters:
        raise ValueError("localization training split is empty")
    result = []
    for adapter in adapters:
        image_paths = adapter["images"]
        sample = by_image.get(tuple(image_paths))
        if len(image_paths) != 1 or sample is None:
            raise ValueError("localization adapter/source image association mismatch")
        answer = (adapter["completion"][0]["content"][0]["text"] if framework == "trl"
                  else adapter["conversations"][1]["value"])
        if answer != sample["qa"]["answer"]:
            raise ValueError("localization adapter changed the source answer")
        record = sources[sample["evidence_id"]]
        if len(record["images"]) != 1 or record["images"][0]["path"] != image_paths[0]:
            raise ValueError("localization sample/source image mismatch")
        image_path = _contained(package, image_paths[0])
        image_sha = hashlib.sha256(image_path.read_bytes()).hexdigest()
        if image_sha != sample["images"][0]["sha256"] or image_sha != record["images"][0]["sha256"]:
            raise ValueError("localization original JPEG hash mismatch")
        with Image.open(image_path) as image:
            if image.format != "JPEG" or image.getexif().get(274) not in (None, 1):
                raise ValueError("localization requires an unrotated original JPEG")
            width, height = image.size
        info = record["metadata"]["image_integrity"][0]
        if info["width"] != width or info["height"] != height:
            raise ValueError("localization decoded source image dimensions disagree")
        source_annotation = record["metadata"]["localization_annotation"]
        annotation_path = _contained(package, source_annotation["path"])
        raw = annotation_path.read_bytes()
        annotation_sha = hashlib.sha256(raw).hexdigest()
        receipt = sample["supervision"]["geometry_receipt"]
        if annotation_sha != source_annotation["sha256"] or receipt["annotation_sha256"] != annotation_sha:
            raise ValueError("localization original annotation identity mismatch")
        annotation = json.loads(raw)
        geometry = validate_localization_box(receipt, annotation, width, height, answer)
        result.append({"sample_id": sample["id"], "image_path": image_path, "image_sha256": image_sha,
            "annotation_sha256": annotation_sha, "geometry": geometry})
    return result


def configure_localization_profile(processor, cases):
    """Disable LF's extra pixel-budget resize only for this explicit profile."""
    image = processor.image_processor
    config = image.to_dict()
    if (config.get("size") != TARGET_SIZE or config.get("do_resize") is not True
            or config.get("do_convert_rgb") is not True or config.get("do_normalize") is not True
            or config.get("do_rescale") is not True or config.get("resample") != 2
            or not math.isclose(config.get("rescale_factor", 0), 1 / 255, rel_tol=0, abs_tol=1e-15)
            or config.get("image_mean") not in ([0.5, 0.5, 0.5], (0.5, 0.5, 0.5))
            or config.get("image_std") not in ([0.5, 0.5, 0.5], (0.5, 0.5, 0.5))):
        raise ValueError("localization requires the fixed full-image 896 MedGemma processor profile")
    for flag in ("do_pan_and_scan", "do_center_crop", "do_pad", "do_flip", "do_rotate"):
        if getattr(image, flag, False):
            raise ValueError("localization forbids crop, padding, pan-and-scan, flip or rotation")
    if getattr(processor, "image_do_pan_and_scan", False):
        raise ValueError("localization forbids framework pan-and-scan")
    old_max = getattr(processor, "image_max_pixels", None)
    old_min = getattr(processor, "image_min_pixels", None)
    max_pixels = max(c["geometry"]["original_size"]["width"] * c["geometry"]["original_size"]["height"]
                     for c in cases)
    processor.image_max_pixels = max_pixels
    processor.image_min_pixels = 1
    return {"version": PROFILE_VERSION, "processor_type": type(image).__name__,
        "validator_implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "framework_worker_implementation_sha256": hashlib.sha256(
            Path(__file__).with_name("framework_validation.py").read_bytes()).hexdigest(),
        "profile_scope": "explicit CPU preprocessing profile; arbitrary training settings are not validated",
        "effective_configuration": config, "full_image_resize_only": True,
        "framework_pre_resize": {"enabled": False, "image_max_pixels": max_pixels,
            "image_min_pixels": 1, "prior_image_max_pixels": old_max, "prior_image_min_pixels": old_min},
        "pan_and_scan": False, "crop": False, "padding": False, "rotation": False,
        "coordinate_convention": "continuous original x/y edges; per-axis full-image resize"}


def reference_pixels(image_path, image_processor):
    """Independent full-image resize/normalization, without processor.__call__."""
    import numpy as np
    from PIL import Image

    with Image.open(image_path) as image:
        original = image.convert("RGB")
        backends = {base.__name__ for base in type(image_processor).__mro__}
        if "PilBackend" in backends:
            values = np.asarray(original.resize((896, 896), Image.Resampling.BILINEAR), dtype=np.float32)
            values = values.transpose(2, 0, 1)
        elif "TorchvisionBackend" in backends:
            import torch
            from torchvision.transforms.v2 import functional as tvf
            from torchvision.transforms import InterpolationMode
            raw = torch.from_numpy(np.array(original)).permute(2, 0, 1).unsqueeze(0)
            values = tvf.resize(raw, [896, 896], interpolation=InterpolationMode.BILINEAR,
                                antialias=True)[0].numpy().astype(np.float32)
        else:
            raise ValueError("unsupported localization processor resize backend")
    return (values * np.float32(1 / 255) - np.float32(0.5)) / np.float32(0.5)


def validate_pixel_identity(actual, expected):
    """Reject spatial transforms even when output dimensions remain correct."""
    import numpy as np

    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != (3, 896, 896) or actual.shape != expected.shape:
        raise ValueError("localization pixel tensor dimensions changed")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError("localization pixel tensor contains nonfinite values")
    maximum = float(np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64))))
    if maximum > 1e-6:
        raise ValueError("localization pixels differ from whole-image resize; crop/pad/rotation/order not verified")
    return {"maximum_absolute_pixel_error": maximum, "absolute_tolerance": 1e-6,
            "independent_full_resize_pixels_verified": True}


def validate_localization_batch(batch, processor, cases, profile):
    pixels = batch["pixel_values"].detach().cpu().float().numpy()
    if len(pixels) != len(cases):
        raise ValueError("localization batch must contain exactly one tensor per source image")
    rows = []
    for actual, case in zip(pixels, cases, strict=True):
        expected = reference_pixels(case["image_path"], processor.image_processor)
        checks = validate_pixel_identity(actual, expected)
        rows.append({"sample_id": case["sample_id"], "image_sha256": case["image_sha256"],
            "annotation_sha256": case["annotation_sha256"], **case["geometry"], **checks})
    return {"status": "passed", "profile": profile, "samples": len(rows), "rows": rows,
        "medical_annotation_accuracy": "not_established", "training_utility": "not_evaluated"}
