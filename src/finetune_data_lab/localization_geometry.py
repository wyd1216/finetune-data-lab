"""Deterministic, source-relative geometry for one unmodified LabelMe image.

This checks source annotation structure and coordinate transformations. It does
not assess whether the annotated region is medically correct.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from fractions import Fraction
from typing import Any


VERSION = "btxrd-single-source-box-1"
_SCALE = 1000


class GeometryRejection(ValueError):
    """A stable, non-sensitive reason for rejecting an unchanged source record."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _reject(code: str) -> None:
    raise GeometryRejection(code)


def _digest(value: Any) -> str:
    try:
        raw = json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError):
        _reject("annotation_not_finite_json")
    return hashlib.sha256(raw).hexdigest()


def geometry_contract() -> dict[str, Any]:
    """Return the versioned public rules; callers must bind them to their run."""
    rules = {
        "version": VERSION,
        "recipe": "exactly_one_rectangle_and_one_polygon_same_literal_label",
        "supervision": "original_source_rectangle_not_independent_medical_truth",
        "coordinate_system": "continuous_pixel_boundaries_top_left_xyxy",
        "image_bounds": "closed_x_0_width_y_0_height",
        "image_transform": "identity_original_JPEG_EXIF_absent_or_1_only",
        "rectangle": "two_distinct_corners_normalized_by_axis_no_clipping",
        "polygon": "at_least_three_unique_points_simple_nonzero_area_inside_rectangle",
        "instance_identity": "no_group_id_inference_no_multiple_shape_pairs",
        "source_labels": "exact_literal_agreement_with_active_source_table_label",
        "normalization": "integer_0_1000_floor_minimum_ceil_maximum",
        "normalization_arithmetic": "exact_rational_of_parsed_binary_float",
        "roundtrip": "outward_coverage_each_edge_error_strictly_less_than_one_grid_unit",
        "medical_accuracy": "not_established_by_coordinate_roundtrip",
        "source_mutation": "none_no_repair_reordering_clipping_or_exif_rotation",
    }
    return {**rules, "rules_sha256": _digest(rules)}


def _dimension(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        _reject("invalid_image_dimensions")
    return value


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _reject("coordinate_not_numeric")
    try:
        number = float(value)
    except (ValueError, OverflowError):
        _reject("coordinate_not_finite")
    if not math.isfinite(number):
        _reject("coordinate_not_finite")
    return number


def _point(value: Any, width: int, height: int) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        _reject("coordinate_not_xy_pair")
    x, y = _number(value[0]), _number(value[1])
    if not (0 <= x <= width and 0 <= y <= height):
        _reject("coordinate_outside_image")
    return x, y


def _orientation(a: tuple, b: tuple, c: tuple) -> int:
    """Orientation with exact fallback for nearly collinear binary floats."""
    p = (b[0] - a[0]) * (c[1] - a[1])
    q = (b[1] - a[1]) * (c[0] - a[0])
    determinant = p - q
    if math.isfinite(determinant) and abs(determinant) > (abs(p) + abs(q)) * 1e-14:
        return 1 if determinant > 0 else -1
    ax, ay, bx, by, cx, cy = map(Fraction, (*a, *b, *c))
    determinant = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    return (determinant > 0) - (determinant < 0)


def _on_segment(a: tuple, b: tuple, p: tuple) -> bool:
    return (
        _orientation(a, b, p) == 0
        and min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
        and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])
    )


def _segments_touch(a: tuple, b: tuple, c: tuple, d: tuple) -> bool:
    ab_c, ab_d = _orientation(a, b, c), _orientation(a, b, d)
    cd_a, cd_b = _orientation(c, d, a), _orientation(c, d, b)
    if ab_c * ab_d < 0 and cd_a * cd_b < 0:
        return True
    return (
        (ab_c == 0 and _on_segment(a, b, c))
        or (ab_d == 0 and _on_segment(a, b, d))
        or (cd_a == 0 and _on_segment(c, d, a))
        or (cd_b == 0 and _on_segment(c, d, b))
    )


def validate_polygon(points: Any, width: int, height: int) -> list[list[float]]:
    """Reject degeneracy, any repeated vertex, crossing, or nonadjacent contact."""
    width, height = _dimension(width), _dimension(height)
    if not isinstance(points, list) or len(points) < 3:
        _reject("polygon_requires_three_points")
    parsed = [_point(p, width, height) for p in points]
    if len(set(parsed)) != len(parsed):
        _reject("polygon_repeated_vertex")
    count = len(parsed)
    for i in range(count):
        a, b, c = parsed[i - 1], parsed[i], parsed[(i + 1) % count]
        if _orientation(a, b, c) == 0 and not _on_segment(a, c, b):
            _reject("polygon_adjacent_edge_overlap")
    for i in range(count):
        for j in range(i + 1, count):
            if j == i + 1 or (i == 0 and j == count - 1):
                continue
            if _segments_touch(parsed[i], parsed[(i + 1) % count], parsed[j], parsed[(j + 1) % count]):
                _reject("polygon_nonadjacent_edge_intersection")
    # Exact binary-float arithmetic also detects a degenerate extremely thin shape.
    twice_area = sum(
        Fraction(parsed[i][0]) * Fraction(parsed[(i + 1) % count][1])
        - Fraction(parsed[(i + 1) % count][0]) * Fraction(parsed[i][1])
        for i in range(count)
    )
    if twice_area == 0:
        _reject("polygon_zero_area")
    return [list(p) for p in parsed]


def _bbox(value: Any, width: int, height: int) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        _reject("bbox_not_xyxy")
    x1, y1 = _point(value[:2], width, height)
    x2, y2 = _point(value[2:], width, height)
    if x1 >= x2 or y1 >= y2:
        _reject("bbox_degenerate_or_reversed")
    return [x1, y1, x2, y2]


def validate_normalized_bbox(value: Any) -> list[int]:
    if not isinstance(value, list) or len(value) != 4:
        _reject("normalized_bbox_not_xyxy")
    if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= _SCALE for v in value):
        _reject("normalized_bbox_not_integer_grid")
    if value[0] >= value[2] or value[1] >= value[3]:
        _reject("normalized_bbox_collapsed_or_reversed")
    return list(value)


def normalize_bbox(pixel_bbox: Any, width: int, height: int) -> list[int]:
    width, height = _dimension(width), _dimension(height)
    box = _bbox(pixel_bbox, width, height)
    values = [Fraction(v) * _SCALE / dimension for v, dimension in zip(box, (width, height, width, height))]
    normalized = [math.floor(values[0]), math.floor(values[1]), math.ceil(values[2]), math.ceil(values[3])]
    return validate_normalized_bbox(normalized)


def inverse_normalized_bbox(normalized_bbox: Any, width: int, height: int) -> list[float]:
    width, height = _dimension(width), _dimension(height)
    box = validate_normalized_bbox(normalized_bbox)
    return [float(Fraction(v * dimension, _SCALE)) for v, dimension in zip(box, (width, height, width, height))]


def roundtrip_checks(pixel_bbox: Any, normalized_bbox: Any, width: int, height: int) -> dict[str, Any]:
    width, height = _dimension(width), _dimension(height)
    box = _bbox(pixel_bbox, width, height)
    normalized = validate_normalized_bbox(normalized_bbox)
    if normalized != normalize_bbox(box, width, height):
        _reject("normalized_bbox_not_source_derived")
    dimensions = (width, height, width, height)
    inverse = [Fraction(v * d, _SCALE) for v, d in zip(normalized, dimensions)]
    original = [Fraction(v) for v in box]
    errors = [abs(a - b) for a, b in zip(inverse, original)]
    outward = all(inverse[i] <= original[i] for i in (0, 1)) and all(inverse[i] >= original[i] for i in (2, 3))
    bounded = all(error < Fraction(d, _SCALE) for error, d in zip(errors, dimensions))
    if not outward or not bounded:
        _reject("quantization_roundtrip_failed")
    return {
        "inverse_pixel_bbox": [float(v) for v in inverse],
        "absolute_edge_error_pixels": [float(v) for v in errors],
        "strict_one_unit_error_bound_pixels": [d / _SCALE for d in dimensions],
        "outward_coverage": outward,
        "strict_one_unit_error_bound": bounded,
        "arithmetic": "exact_rational_of_parsed_binary_float",
        "establishes_medical_annotation_accuracy": False,
    }


def _source_binding(
    annotation: dict[str, Any], width: int, height: int, original_labels: list[str], image_identity: dict[str, Any]
) -> None:
    if not isinstance(annotation, dict) or not isinstance(image_identity, dict):
        _reject("annotation_or_image_identity_not_object")
    if image_identity.get("image_format") != "JPEG":
        _reject("unsupported_actual_image_format")
    orientation = image_identity.get("exif_orientation")
    if isinstance(orientation, bool) or (orientation is not None and (type(orientation) is not int or orientation != 1)):
        _reject("unsupported_exif_orientation")
    if annotation.get("imageWidth") != width or annotation.get("imageHeight") != height:
        _reject("annotation_image_dimensions_mismatch")
    if type(annotation.get("imageWidth")) is not int or type(annotation.get("imageHeight")) is not int:
        _reject("annotation_image_dimensions_not_integer")
    # If callers include independently decoded dimensions, bind them as well.
    if any(key in image_identity and image_identity[key] != value for key, value in (("width", width), ("height", height))):
        _reject("image_identity_dimensions_mismatch")
    path = annotation.get("imagePath")
    expected = image_identity.get("image_path")
    if not isinstance(path, str) or not path or "/" in path or "\\" in path or path in (".", ".."):
        _reject("annotation_image_path_not_basename")
    if path != expected:
        _reject("annotation_image_path_mismatch")
    if not isinstance(original_labels, list) or not original_labels or any(not isinstance(v, str) or not v for v in original_labels):
        _reject("active_source_labels_invalid")
    if len(set(original_labels)) != len(original_labels):
        _reject("active_source_labels_repeated")


def audit_annotation_geometry(
    annotation: dict[str, Any],
    width: int,
    height: int,
    original_labels: list[str],
    *,
    image_identity: dict[str, Any],
    annotation_sha256: str | None = None,
) -> dict[str, Any]:
    """Check every source shape before applying the single-box sampling recipe.

    Multi-shape annotations are audited individually, without assigning them to
    independent lesions or inventing rectangle/polygon instance relationships.
    A single-pair candidate must subsequently pass ``derive_localization``.
    """
    width, height = _dimension(width), _dimension(height)
    errors: list[dict[str, Any]] = []
    try:
        _source_binding(annotation, width, height, original_labels, image_identity)
    except GeometryRejection as error:
        errors.append({"shape_index": None, "code": error.code})
    if not isinstance(annotation, dict):
        _reject("annotation_or_image_identity_not_object")
    canonical_sha = None
    try:
        canonical_sha = _digest(annotation)
    except GeometryRejection as error:
        errors.append({"shape_index": None, "code": error.code})
    shapes = annotation.get("shapes")
    if not isinstance(shapes, list) or not shapes:
        errors.append({"shape_index": None, "code": "source_shapes_missing"})
        shapes = []
    shape_results = []
    for index, shape in enumerate(shapes):
        result: dict[str, Any] = {"shape_index": index, "valid": False, "errors": []}
        if not isinstance(shape, dict):
            result["errors"].append("source_shape_not_object")
        else:
            kind = shape.get("shape_type")
            result["shape_type"] = kind
            result["source_shape_label"] = shape.get("label")
            if not isinstance(shape.get("label"), str) or not isinstance(original_labels, list) or shape.get("label") not in original_labels:
                result["errors"].append("shape_label_not_active_in_source_table")
            try:
                if kind == "rectangle":
                    corners = shape.get("points")
                    if not isinstance(corners, list) or len(corners) != 2:
                        _reject("rectangle_requires_two_corners")
                    a, b = (_point(p, width, height) for p in corners)
                    result["pixel_bbox"] = _bbox([min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])], width, height)
                elif kind == "polygon":
                    parsed = validate_polygon(shape.get("points"), width, height)
                    result["point_count"] = len(parsed)
                else:
                    _reject("source_shape_type_unsupported")
            except GeometryRejection as error:
                result["errors"].append(error.code)
        result["valid"] = not result["errors"]
        errors.extend({"shape_index": index, "code": code} for code in result["errors"])
        shape_results.append(result)
    return {
        "version": "btxrd-source-shape-audit-1",
        "geometry_contract": geometry_contract(),
        "image_width": width,
        "image_height": height,
        "image_identity": copy.deepcopy(image_identity),
        "annotation_sha256": annotation_sha256,
        "annotation_canonical_sha256": canonical_sha,
        "shape_count": len(shapes),
        "all_shape_results": shape_results,
        "geometry_errors": errors,
        "all_source_shapes_checked": True,
        "source_geometry_valid": not errors,
        "multiple_shapes_instance_pairing": "not_inferred",
        "medical_accuracy_verified": False,
        "single_box_recipe_passed": False,
    }


def derive_localization(
    annotation: dict[str, Any],
    width: int,
    height: int,
    original_labels: list[str],
    *,
    image_identity: dict[str, Any],
    annotation_sha256: str | None = None,
) -> dict[str, Any]:
    """Derive one source rectangle, retaining all source shape values unmodified.

    The caller must obtain format, EXIF, size and byte/pixel identities from the
    actual decoded image. Source-table labels are literal activated fields, not
    model-derived diagnoses. All other source fields remain in the audit package.
    """
    width, height = _dimension(width), _dimension(height)
    _source_binding(annotation, width, height, original_labels, image_identity)
    shapes = annotation.get("shapes")
    if not isinstance(shapes, list) or len(shapes) != 2 or any(not isinstance(s, dict) for s in shapes):
        _reject("unsupported_shape_count")
    kinds = [shape.get("shape_type") for shape in shapes]
    if sorted(kinds, key=str) != ["polygon", "rectangle"]:
        _reject("requires_one_rectangle_and_one_polygon")
    rectangle_index, polygon_index = kinds.index("rectangle"), kinds.index("polygon")
    rectangle, polygon = shapes[rectangle_index], shapes[polygon_index]
    label = rectangle.get("label")
    if not isinstance(label, str) or not label or label != polygon.get("label"):
        _reject("shape_literal_label_mismatch")
    if label not in original_labels:
        _reject("shape_label_not_active_in_source_table")
    if any(shape.get("group_id") is not None for shape in shapes):
        _reject("group_id_semantics_unsupported")
    corners = rectangle.get("points")
    if not isinstance(corners, list) or len(corners) != 2:
        _reject("rectangle_requires_two_corners")
    a, b = (_point(p, width, height) for p in corners)
    pixel_bbox = _bbox([min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])], width, height)
    polygon_points = validate_polygon(polygon.get("points"), width, height)
    if any(not (pixel_bbox[0] <= p[0] <= pixel_bbox[2] and pixel_bbox[1] <= p[1] <= pixel_bbox[3]) for p in polygon_points):
        _reject("polygon_outside_source_rectangle")
    normalized_bbox = normalize_bbox(pixel_bbox, width, height)
    if annotation_sha256 is not None and (
        not isinstance(annotation_sha256, str) or len(annotation_sha256) != 64 or any(c not in "0123456789abcdef" for c in annotation_sha256)
    ):
        _reject("annotation_sha256_invalid")
    # Strict JSON serialization binds all fields, including unused source metadata.
    canonical_sha = _digest(annotation)
    _digest(image_identity)
    return {
        "version": VERSION,
        "contract": geometry_contract(),
        "image_width": width,
        "image_height": height,
        "image_identity": copy.deepcopy(image_identity),
        "annotation_sha256": annotation_sha256,
        "annotation_canonical_sha256": canonical_sha,
        "raw_shapes_sha256": _digest(shapes),
        "raw_shapes": copy.deepcopy(shapes),
        "shape_indices": {"rectangle": rectangle_index, "polygon": polygon_index},
        "source_shape_label": label,
        "original_labels": list(original_labels),
        "pixel_bbox": pixel_bbox,
        "polygon_points": polygon_points,
        "normalized_bbox": normalized_bbox,
        "roundtrip_checks": roundtrip_checks(pixel_bbox, normalized_bbox, width, height),
        "instance_count": None,
        "supervision_status": "source_reference_geometry_not_independently_medically_verified",
    }


def validate_localization_receipt(
    annotation: dict[str, Any],
    receipt: dict[str, Any],
    original_labels: list[str],
    image_identity: dict[str, Any],
) -> dict[str, Any]:
    """Recompute the complete receipt; no stored pass flag is authoritative."""
    if not isinstance(receipt, dict):
        _reject("localization_receipt_not_object")
    expected = derive_localization(
        annotation,
        receipt.get("image_width"),
        receipt.get("image_height"),
        original_labels,
        image_identity=image_identity,
        annotation_sha256=receipt.get("annotation_sha256"),
    )
    if _digest(expected) != _digest(receipt):
        _reject("localization_receipt_mismatch")
    return expected
