"""Score predictions against an immutable schema-6 source-reference package."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate prediction JSON field: " + key)
        result[key] = value
    return result


def _finite_json(value):
    raise ValueError("Nonfinite prediction JSON constant: " + value)


def score_localization_package(package: Path, predictions: Path, output: Path) -> dict:
    from .export import verify_export
    from .localization_metrics import score_predictions

    package = Path(package).resolve(strict=True)
    predictions = Path(predictions).resolve(strict=True)
    output = Path(output).resolve()
    if output == package or output.is_relative_to(package) or output == predictions:
        raise ValueError("Scoring output must be separate from immutable package and prediction input")
    if output.exists() or output.is_symlink():
        raise FileExistsError("Scoring output exists; select a new report path")
    verified = verify_export(package)
    if verified.get("schema_version") != 6:
        raise ValueError("Localization package scoring requires schema 6")
    samples = [json.loads(line) for line in (package / "accepted.jsonl").read_text().splitlines() if line.strip()]
    references = []
    for sample in samples:
        geometry = sample["supervision"]["geometry_receipt"]
        references.append({"id": sample["id"], "reference_bbox": geometry["normalized_bbox"],
            "source_pixel_bbox": geometry["pixel_bbox"], "width": geometry["image_width"],
            "height": geometry["image_height"]})
    raw = predictions.read_bytes()
    if len(raw) > 64_000_000:
        raise ValueError("Prediction file exceeds the bounded local scoring size")
    rows = [json.loads(line, object_pairs_hook=_unique_object, parse_constant=_finite_json)
            for line in raw.splitlines() if line.strip()]
    report = {"schema_version": 1, "purpose": "development_source_reference_localization_scoring",
        "reference_package_manifest_sha256": hashlib.sha256((package / "manifest.json").read_bytes()).hexdigest(),
        "prediction_file_sha256": hashlib.sha256(raw).hexdigest(),
        "metrics": score_predictions(references, rows), "model_calls": 0,
        "independent_medical_validation": "not_established", "training_utility": "not_evaluated",
        "interpretation": "Source-annotation agreement; reference replay and constructed errors are not model accuracy or clinical validation"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return report
