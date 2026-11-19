"""Pure source-relative target-presence and localization engineering metrics.

References are provider-declared evidence, not medical truth verified by this
scorer. ``no_target`` is a presence decision; ``abstain`` is not. Unresolved
references remain in the audit but never enter correctness or IoU denominators.
Coordinates describe continuous boundaries on the integer 0--1000 grid.
"""
from __future__ import annotations

from collections import Counter
import copy
import json
import math

VERSION = "reference-detection-metrics-1"
IOU_THRESHOLDS = (0.5, 0.75)
REFERENCE_STATES = ("present", "absent", "unresolved")
PREDICTION_STATES = ("localized", "no_target", "abstain", "error", "invalid", "empty", "missing")


def _reject_constant(value: str):
    raise ValueError("nonfinite_json_constant")


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("nonfinite_json_number")
    return result


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_json_key: " + key)
        result[key] = value
    return result


def parse_json(text: str) -> object:
    """Parse strict JSON without duplicate object keys or nonfinite numbers.

    File adapters should use this function before passing decoded rows to the
    scorer: duplicate keys cannot be recovered after ordinary JSON decoding.
    """
    if type(text) is not str:
        raise ValueError("json_input_is_not_a_string")
    try:
        return json.loads(text, object_pairs_hook=_unique_object,
                          parse_constant=_reject_constant, parse_float=_finite_float)
    except (RecursionError, OverflowError) as error:
        raise ValueError("json_input_exceeds_parser_limits") from error


def _identity(row: dict, kind: str) -> str:
    if type(row) is not dict or type(row.get("id")) is not str or not row["id"].strip():
        raise ValueError(f"{kind} requires a nonempty string id")
    return row["id"]


def _box(value: object) -> list[int]:
    if type(value) is not list or len(value) != 4:
        raise ValueError("box_requires_four_integer_coordinates")
    if any(type(v) is not int or not 0 <= v <= 1000 for v in value):
        raise ValueError("box_requires_integer_coordinates_in_0_1000")
    if value[0] >= value[2] or value[1] >= value[3]:
        raise ValueError("box_is_degenerate_or_reversed")
    return list(value)


def _json_value(value: object) -> None:
    """Validate metadata representation only; never adjudicate its content."""
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is list:
        for child in value:
            _json_value(child)
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for child in value.values():
            _json_value(child)
        return
    raise ValueError("metadata_must_be_finite_json_values_with_string_object_keys")


def _metadata(value: object, name: str, *, nonempty: bool = False) -> dict:
    if type(value) is not dict or (nonempty and not value):
        raise ValueError(name + " requires " + ("a nonempty dictionary" if nonempty else "a dictionary"))
    try:
        _json_value(value)
        return copy.deepcopy(value)
    except RecursionError:
        raise ValueError("metadata_exceeds_parser_limits") from None


def _prediction(row: dict) -> tuple[str, list[int] | None, str | None]:
    state = row.get("state")
    if type(state) is not str or state not in ("localized", "no_target", "abstain", "error"):
        return "invalid", None, "unsupported_prediction_state"
    if any(key in row for key in ("bbox", "prediction_bbox", "reference_bbox")):
        return "invalid", None, "coordinate_alias_is_not_allowed_use_localized_answer"
    if state != "localized" and "answer" in row:
        return "invalid", None, "nonlocalized_state_must_not_include_answer"
    if "error_reason" in row and (state != "error" or type(row["error_reason"]) is not str):
        return "invalid", None, "error_reason_requires_error_state_and_string"
    if state == "error":
        return state, None, row.get("error_reason", "prediction_execution_error")
    if state in ("no_target", "abstain"):
        return state, None, "explicit_no_target" if state == "no_target" else "explicit_abstention"
    answer = row.get("answer")
    if type(answer) is not str:
        return "invalid", None, "localized_answer_is_not_a_string"
    if not answer.strip():
        return "empty", None, "localized_answer_is_empty"
    try:
        value = parse_json(answer)
        return "localized", _box(value), None
    except ValueError as error:
        return "invalid", None, str(error)


def _geometry(prediction: list[int], reference: list[int]) -> dict[str, float]:
    intersection = max(0, min(prediction[2], reference[2]) - max(prediction[0], reference[0])) * max(
        0, min(prediction[3], reference[3]) - max(prediction[1], reference[1]))
    predicted_area = (prediction[2] - prediction[0]) * (prediction[3] - prediction[1])
    reference_area = (reference[2] - reference[0]) * (reference[3] - reference[1])
    return {"iou": intersection / (predicted_area + reference_area - intersection),
            "reference_area_coverage": intersection / reference_area,
            "prediction_area_ratio": predicted_area / reference_area}


def _rate(numerator: int | float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def score_predictions(references: list[dict], predictions: list[dict]) -> dict:
    """Score one optional prediction per reference without changing inputs.

    References require ``id``, ``reference_state`` (present/absent/unresolved),
    an identical nonempty ``target_scope`` string, and a nonempty JSON-object
    ``reference_evidence``. Optional ``provenance`` must be a JSON object.
    Only present references have a strict integer ``reference_bbox``.

    Predictions require ``id`` and ``state`` (localized/no_target/abstain/error).
    Only localized has ``answer``: a JSON string containing exactly four integer
    coordinates. Other states must omit answer and coordinate fields, even null.
    Malformed predictions remain invalid audit rows; ambiguous identity, mixed
    scopes, and malformed references block scoring rather than shrink denominators.
    """
    if type(references) is not list or type(predictions) is not list:
        raise ValueError("references and predictions must be lists")
    reference_map, prediction_map = {}, {}
    target_scope = None
    for reference in references:
        identity = _identity(reference, "reference")
        if identity in reference_map:
            raise ValueError("duplicate reference id: " + identity)
        state, scope = reference.get("reference_state"), reference.get("target_scope")
        if type(state) is not str or state not in REFERENCE_STATES:
            raise ValueError("invalid reference state: " + identity)
        if type(scope) is not str or not scope.strip():
            raise ValueError("reference requires a nonempty target_scope: " + identity)
        if target_scope is not None and scope != target_scope:
            raise ValueError("mixed target_scope references are not comparable")
        target_scope = scope
        if any(key in reference for key in ("bbox", "prediction_bbox")):
            raise ValueError("invalid reference coordinate alias: " + identity)
        if state != "present" and "reference_bbox" in reference:
            raise ValueError("absent/unresolved reference must not include reference_bbox: " + identity)
        try:
            box = _box(reference.get("reference_bbox")) if state == "present" else None
            evidence = _metadata(reference.get("reference_evidence"), "reference_evidence", nonempty=True)
            provenance = (_metadata(reference["provenance"], "provenance")
                          if "provenance" in reference else None)
        except ValueError as error:
            raise ValueError(f"invalid reference {identity}: {error}") from None
        reference_map[identity] = {"reference_state": state, "reference_bbox": box,
                                   "reference_evidence": evidence, "provenance": provenance}
    for prediction in predictions:
        identity = _identity(prediction, "prediction")
        if identity in prediction_map:
            raise ValueError("duplicate prediction id: " + identity)
        if identity not in reference_map:
            raise ValueError("unknown prediction id: " + identity)
        prediction_map[identity] = prediction

    rows = []
    for identity, reference in sorted(reference_map.items()):
        prediction = prediction_map.get(identity)
        state, box, reason = (_prediction(prediction) if prediction is not None else
                              ("missing", None, "prediction_row_missing"))
        reference_state = reference["reference_state"]
        decision = state in ("localized", "no_target")
        correctness = ((state == "localized") == (reference_state == "present")
                       if reference_state != "unresolved" and decision else None)
        row = {"id": identity, "target_scope": target_scope, **reference,
               "prediction_state": state, "prediction_bbox": box, "reason": reason,
               "presence_correct": correctness,
               "iou": None, "reference_area_coverage": None, "prediction_area_ratio": None}
        if reference_state == "present" and state == "localized":
            row.update(_geometry(box, reference["reference_bbox"]))
        rows.append(row)

    reference_counts = Counter(row["reference_state"] for row in rows)
    prediction_counts = Counter(row["prediction_state"] for row in rows)
    determinate = [row for row in rows if row["reference_state"] != "unresolved"]
    present = [row for row in rows if row["reference_state"] == "present"]
    absent = [row for row in rows if row["reference_state"] == "absent"]
    present_counts = Counter(row["prediction_state"] for row in present)
    absent_counts = Counter(row["prediction_state"] for row in absent)
    tp, fn = present_counts["localized"], present_counts["no_target"]
    fp, tn = absent_counts["localized"], absent_counts["no_target"]
    decided = tp + fn + fp + tn
    ious = [row["iou"] for row in present if row["iou"] is not None]
    hits = {str(threshold): sum(value >= threshold for value in ious) for threshold in IOU_THRESHOLDS}
    return {
        "version": VERSION,
        "scope": "source_relative_engineering_not_clinical_performance",
        "target_scope": target_scope,
        "reference_evidence_status": "provider_declared_not_verified_by_scorer",
        "reference_count": len(rows), "prediction_count": len(prediction_map),
        "reference_state_counts": {state: reference_counts[state] for state in REFERENCE_STATES},
        "prediction_state_counts": {state: prediction_counts[state] for state in PREDICTION_STATES},
        "provided_coverage": _rate(len(prediction_map), len(rows)),
        "presence_metrics": {
            "determinate_reference_count": len(determinate),
            "present_reference_count": len(present), "absent_reference_count": len(absent),
            "unresolved_reference_count_excluded": reference_counts["unresolved"],
            "true_positive_count": tp, "false_negative_count": fn,
            "false_positive_count": fp, "true_negative_count": tn,
            "decision_count": decided, "nondecision_count": len(determinate) - decided,
            "present_prediction_state_counts": {state: present_counts[state] for state in PREDICTION_STATES},
            "absent_prediction_state_counts": {state: absent_counts[state] for state in PREDICTION_STATES},
            "decision_coverage": _rate(decided, len(determinate)),
            "present_decision_coverage": _rate(tp + fn, len(present)),
            "absent_decision_coverage": _rate(fp + tn, len(absent)),
            "correct_presence_utility_all_determinate_references": _rate(tp + tn, len(determinate)),
            "accuracy_decided_references": _rate(tp + tn, decided),
            "correct_presence_rate_all_present_references": _rate(tp, len(present)),
            "correct_absence_rate_all_absent_references": _rate(tn, len(absent)),
            "false_positive_rate_all_absent_references": _rate(fp, len(absent)),
            "false_positive_rate_decided_absent_references": _rate(fp, fp + tn),
        },
        "localization_metrics": {
            "present_reference_count": len(present), "localized_present_prediction_count": len(ious),
            "localized_present_coverage": _rate(len(ious), len(present)),
            "mean_iou_all_present_references": _rate(math.fsum(ious), len(present)),
            "mean_iou_localized_present_predictions": _rate(math.fsum(ious), len(ious)),
            "iou_thresholds": list(IOU_THRESHOLDS), "iou_hits": hits,
            "iou_hit_rates_all_present_references": {key: _rate(value, len(present)) for key, value in hits.items()},
        },
        "aggregation": {
            "reference_evidence_is_provider_declared_not_verified": True,
            "unresolved_references_excluded_from_presence_correctness_and_iou_denominators": True,
            "abstain_error_invalid_empty_missing_are_not_presence_decisions": True,
            "nondecisions_are_neither_true_negative_nor_false_positive_nor_false_negative": True,
            "all_present_iou_utility_nonlocalized_contribution": 0,
            "all_determinate_presence_utility_nondecision_contribution": 0,
            "conditional_rates_require_their_reported_decision_coverage": True,
            "iou_thresholds_are_descriptive_geometry_not_medical_acceptance": True,
        },
        "rows": rows,
    }
