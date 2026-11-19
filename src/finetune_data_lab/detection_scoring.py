"""File interface for explicit source-relative detection references.

Unlike a dataset validator, this interface does not establish that a supplied
reference is true. It records the exact reference and prediction inputs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def score_detection_files(references: Path, predictions: Path, output: Path) -> dict:
    from .detection_metrics import parse_json, score_predictions

    references = Path(references).resolve(strict=True)
    predictions = Path(predictions).resolve(strict=True)
    output = Path(output)
    if output.is_symlink():
        raise ValueError("Scoring output must not be a symlink")
    output = output.resolve()
    if output in (references, predictions):
        raise ValueError("Scoring output must differ from both input files")
    # A manifest-bound input can be part of an immutable package. Adding even
    # an unrelated result inside that package would change its exact inventory.
    for source in (references, predictions):
        for parent in source.parents:
            if (parent / "manifest.json").is_file() and output.is_relative_to(parent):
                raise ValueError("Write scores outside manifest-bound input directories")
    if output.exists() or output.is_symlink():
        raise FileExistsError("Scoring output exists; choose a new report")
    blobs = []
    for source in (references, predictions):
        if source.stat().st_size > 64_000_000:
            raise ValueError("Scoring input exceeds the bounded local file size")
        raw = source.read_bytes()
        if len(raw) > 64_000_000:
            raise ValueError("Scoring input exceeds the bounded local file size")
        blobs.append(raw)
    rows = [[parse_json(line.decode("utf-8")) for line in raw.splitlines() if line.strip()]
            for raw in blobs]
    report = {
        "schema_version": 1,
        "purpose": "source_relative_detection_scoring_of_declared_references",
        "reference_file_sha256": hashlib.sha256(blobs[0]).hexdigest(),
        "prediction_file_sha256": hashlib.sha256(blobs[1]).hexdigest(),
        "reference_truth_verified_by_this_scorer": False,
        "metrics": score_predictions(*rows),
        "model_calls": 0,
        "network_requests": 0,
        "independent_medical_validation": "not_established",
        "interpretation": "Declared reference agreement only; explicit absent is distinct from abstain, missing annotation and unresolved reference",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return report
