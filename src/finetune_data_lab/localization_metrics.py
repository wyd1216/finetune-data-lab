"""Pure reference-relative localization metrics; no model or clinical judgment.

Coordinates describe continuous box boundaries, without a pixel ``+1`` term.
The primary reference is the same integer 0--1000 grid used by the SFT answer.
Missing, invalid, empty, abstained and errored predictions contribute zero to
the all-reference utility mean, but are never represented as valid boxes.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
import json
import math

VERSION = "reference-localization-metrics-1"
IOU_THRESHOLDS = (0.5, 0.75)


def _identity(row: dict, kind: str) -> str:
    if not isinstance(row, dict) or type(row.get("id")) is not str or not row["id"].strip():
        raise ValueError(f"{kind} requires a nonempty string id")
    return row["id"]


def _grid_box(value: object) -> list[int]:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError("box_requires_four_integer_coordinates")
    if any(type(number) is not int or not 0 <= number <= 1000 for number in value):
        raise ValueError("box_requires_integer_coordinates_in_0_1000")
    if value[0] >= value[2] or value[1] >= value[3]:
        raise ValueError("box_is_degenerate_or_reversed")
    return list(value)


def _pixel_reference(row: dict) -> tuple[list[float], int, int] | None:
    if "source_pixel_bbox" not in row:
        return None
    box, width, height = row["source_pixel_bbox"], row.get("width"), row.get("height")
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError("source_pixel_bbox requires positive integer width and height")
    if not isinstance(box, list) or len(box) != 4 or any(type(v) not in (int, float) for v in box):
        raise ValueError("source_pixel_bbox requires four finite numbers")
    try:
        values = [float(v) for v in box]
        if not all(math.isfinite(v) for v in [*values, float(width), float(height)]):
            raise ValueError("nonfinite source coordinates or image dimensions")
    except (OverflowError, ValueError):
        raise ValueError("source_pixel_bbox requires finite coordinates and dimensions") from None
    if not (0 <= values[0] < values[2] <= width and 0 <= values[1] < values[3] <= height):
        raise ValueError("source_pixel_bbox is outside the image, degenerate or reversed")
    return values, width, height


def _geometry(prediction: list, reference: list) -> dict[str, float]:
    intersection = max(0, min(prediction[2], reference[2]) - max(prediction[0], reference[0])) * max(
        0, min(prediction[3], reference[3]) - max(prediction[1], reference[1]))
    predicted_area = (prediction[2] - prediction[0]) * (prediction[3] - prediction[1])
    reference_area = (reference[2] - reference[0]) * (reference[3] - reference[1])
    return {"iou": intersection / (predicted_area + reference_area - intersection),
            "reference_area_coverage": intersection / reference_area,
            "prediction_area_ratio": predicted_area / reference_area}


def _reject_json_constant(value: str):
    raise ValueError("nonfinite_json_constant")


def _source_pixel_iou(box: list[int], source_box: list[float], width: int, height: int) -> float:
    # Exact ratios avoid overflow/underflow in areas for otherwise finite input
    # floats. Source numbers retain their parsed binary-float meaning.
    predicted = [Fraction(value * dimension, 1000) for value, dimension in
                 zip(box, (width, height, width, height), strict=True)]
    reference = [Fraction(value) for value in source_box]
    intersection = max(0, min(predicted[2], reference[2]) - max(predicted[0], reference[0])) * max(
        0, min(predicted[3], reference[3]) - max(predicted[1], reference[1]))
    predicted_area = (predicted[2]-predicted[0]) * (predicted[3]-predicted[1])
    reference_area = (reference[2]-reference[0]) * (reference[3]-reference[1])
    return float(intersection / (predicted_area + reference_area - intersection))


def _prediction_box(row: dict) -> tuple[str, list[int] | None, str | None]:
    answer = row.get("answer")
    if type(answer) is not str:
        return "invalid", None, "prediction_answer_is_not_a_string"
    if not answer.strip():
        return "empty", None, "prediction_answer_is_empty"
    try:
        value = json.loads(answer, parse_constant=_reject_json_constant)
    except (ValueError, RecursionError):
        return "invalid", None, "prediction_answer_is_not_strict_json"
    try:
        return "valid", _grid_box(value), None
    except ValueError as error:
        return "invalid", None, str(error)


def score_predictions(references: list[dict], predictions: list[dict]) -> dict:
    """Score one optional prediction per known reference, preserving failures.

    References have ``id`` and ``reference_bbox``. An optional original floating
    ``source_pixel_bbox`` additionally requires integer ``width`` and ``height``.
    Extra reference audit fields are allowed and never passed to a model here.
    Predictions have ``id`` and ``status`` (prediction, abstain or error); a
    prediction's ``answer`` is parsed without extraction, repair or coercion.

    ``prediction_count`` counts all supplied rows, including abstain/error.
    ``valid_coverage`` counts only usable boxes divided by all references. The
    optional pixel mean uses only references with original pixel geometry as
    its denominator, and discloses that count independently.
    """
    if not isinstance(references, list) or not isinstance(predictions, list):
        raise ValueError("references and predictions must be lists")
    reference_map, prediction_map, pixel_references = {}, {}, {}
    for row in references:
        identity = _identity(row, "reference")
        if identity in reference_map:
            raise ValueError("duplicate reference id: " + identity)
        try:
            reference_map[identity] = _grid_box(row.get("reference_bbox"))
            pixel = _pixel_reference(row)
        except ValueError as error:
            raise ValueError(f"invalid reference {identity}: {error}") from None
        if pixel is not None:
            pixel_references[identity] = pixel
    for row in predictions:
        identity = _identity(row, "prediction")
        if identity in prediction_map:
            raise ValueError("duplicate prediction id: " + identity)
        if identity not in reference_map:
            raise ValueError("unknown prediction id: " + identity)
        if row.get("status") not in ("prediction", "abstain", "error"):
            raise ValueError("unsupported prediction status: " + identity)
        if "error_reason" in row and type(row["error_reason"]) is not str:
            raise ValueError("error_reason must be a string: " + identity)
        prediction_map[identity] = row

    rows = []
    for identity in sorted(reference_map):
        prediction = prediction_map.get(identity)
        box, reason = None, None
        if prediction is None:
            status, reason = "missing", "prediction_row_missing"
        elif prediction["status"] in ("abstain", "error"):
            status = prediction["status"]
            reason = (prediction.get("error_reason", "prediction_execution_error") if status == "error"
                      else "explicit_abstention")
        else:
            status, box, reason = _prediction_box(prediction)
        row = {"id": identity, "status": status, "reason": reason,
               "reference_bbox": list(reference_map[identity]), "prediction_bbox": box,
               "iou": None, "reference_area_coverage": None, "prediction_area_ratio": None,
               "source_pixel_iou": None}
        if status == "valid":
            row.update(_geometry(box, reference_map[identity]))
            if identity in pixel_references:
                source_box, width, height = pixel_references[identity]
                row["source_pixel_iou"] = _source_pixel_iou(box, source_box, width, height)
        rows.append(row)
    counts = Counter(row["status"] for row in rows)
    total, valid = len(reference_map), counts["valid"]
    ious = [row["iou"] for row in rows if row["status"] == "valid"]
    pixel_ious = [row["source_pixel_iou"] for row in rows if row["source_pixel_iou"] is not None]
    pixel_count, pixel_valid = len(pixel_references), len(pixel_ious)
    hits = {str(threshold): sum(value >= threshold for value in ious) for threshold in IOU_THRESHOLDS}
    return {"version": VERSION, "scope": "reference_relative_geometry_utility_not_clinical_validation",
            "reference_count": total, "prediction_count": len(prediction_map),
            **{status + "_count": counts[status] for status in ("valid", "abstain", "error", "invalid", "empty", "missing")},
            "provided_coverage": len(prediction_map) / total if total else None,
            "valid_coverage": valid / total if total else None,
            "mean_iou_all_references": math.fsum(ious) / total if total else None,
            "mean_iou_valid_predictions": math.fsum(ious) / valid if valid else None,
            "iou_thresholds": list(IOU_THRESHOLDS), "iou_hits": hits,
            "iou_hit_rates_all_references": {key: value / total if total else None for key, value in hits.items()},
            "source_pixel_metrics": {"reference_count": pixel_count, "valid_prediction_count": pixel_valid,
                "mean_iou_all_references_with_source_pixels": math.fsum(pixel_ious) / pixel_count if pixel_count else None,
                "mean_iou_valid_predictions_with_source_pixels": math.fsum(pixel_ious) / pixel_valid if pixel_valid else None},
            "aggregation": {"missing_invalid_empty_abstain_error_iou_contribution": 0,
                "conditional_mean_excludes_predictions_without_valid_boxes": True,
                "iou_thresholds_are_descriptive_geometry_not_medical_acceptance": True,
                "source_pixel_metrics_exclude_references_without_original_pixel_geometry": True,
                "negative_reference_performance": "not_evaluated"},
            "rows": rows}
