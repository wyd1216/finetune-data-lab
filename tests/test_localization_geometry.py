"""Synthetic geometric counterexamples; no real medical records or network."""

import copy
import math

import pytest

from finetune_data_lab.localization_geometry import (
    GeometryRejection,
    audit_annotation_geometry,
    derive_localization,
    geometry_contract,
    inverse_normalized_bbox,
    normalize_bbox,
    roundtrip_checks,
    validate_localization_receipt,
    validate_normalized_bbox,
    validate_polygon,
)


@pytest.fixture
def annotation():
    # Fictional region, deliberately non-square image and asymmetric rectangle.
    return {
        "version": "synthetic-labelme",
        "imageWidth": 1200,
        "imageHeight": 800,
        "imagePath": "synthetic-region.jpeg",
        "flags": {},
        "shapes": [
            {"shape_type": "rectangle", "label": "synthetic source class", "points": [[120.25, 80.5], [960.75, 640.25]], "group_id": None, "flags": {}},
            {"shape_type": "polygon", "label": "synthetic source class", "points": [[140, 100], [900, 100], [800, 620], [200, 600]], "group_id": None, "flags": {}},
        ],
    }


@pytest.fixture
def identity():
    return {"image_format": "JPEG", "image_path": "synthetic-region.jpeg", "exif_orientation": None, "byte_sha256": "1" * 64, "pixel_sha256": "2" * 64}


def derive(annotation, identity):
    return derive_localization(annotation, 1200, 800, ["synthetic source class"], image_identity=identity, annotation_sha256="a" * 64)


def rejected(annotation, identity, expected):
    with pytest.raises(GeometryRejection) as error:
        derive(annotation, identity)
    assert error.value.code == expected


def test_source_values_and_shapes_preserved_and_receipt_recomputed(annotation, identity):
    before = copy.deepcopy(annotation)
    receipt = derive(annotation, identity)
    assert annotation == before
    assert receipt["raw_shapes"] == annotation["shapes"]
    assert receipt["raw_shapes"] is not annotation["shapes"]
    assert receipt["shape_indices"] == {"rectangle": 0, "polygon": 1}
    assert receipt["pixel_bbox"] == [120.25, 80.5, 960.75, 640.25]
    assert receipt["normalized_bbox"] == [100, 100, 801, 801]
    assert receipt["instance_count"] is None
    assert receipt["roundtrip_checks"]["outward_coverage"]
    assert receipt["roundtrip_checks"]["strict_one_unit_error_bound"]
    assert not receipt["roundtrip_checks"]["establishes_medical_annotation_accuracy"]
    assert validate_localization_receipt(annotation, receipt, ["synthetic source class"], identity) == receipt


@pytest.mark.parametrize("corners", [
    [[960.75, 640.25], [120.25, 80.5]],
    [[960.75, 80.5], [120.25, 640.25]],
    [[120.25, 640.25], [960.75, 80.5]],
])
def test_corner_order_is_normalized_without_modifying_raw(annotation, identity, corners):
    annotation["shapes"][0]["points"] = corners
    receipt = derive(annotation, identity)
    assert receipt["pixel_bbox"] == [120.25, 80.5, 960.75, 640.25]
    assert receipt["raw_shapes"][0]["points"] == corners


def test_reversed_shape_order_records_actual_indices(annotation, identity):
    annotation["shapes"].reverse()
    receipt = derive(annotation, identity)
    assert receipt["shape_indices"] == {"rectangle": 1, "polygon": 0}


@pytest.mark.parametrize("orientation", [2, 3, 4, 5, 6, 7, 8, 0, True, 1.0, "1"])
def test_exif_must_not_silently_change_coordinate_frame(annotation, identity, orientation):
    identity["exif_orientation"] = orientation
    rejected(annotation, identity, "unsupported_exif_orientation")


def test_exif_orientation_one_is_supported(annotation, identity):
    identity["exif_orientation"] = 1
    assert derive(annotation, identity)["image_width"] == 1200


@pytest.mark.parametrize("image_format", ["PNG", "MPO", "BMP", "jpeg", None])
def test_actual_image_format_is_explicit(annotation, identity, image_format):
    identity["image_format"] = image_format
    rejected(annotation, identity, "unsupported_actual_image_format")


@pytest.mark.parametrize("key,value,code", [
    ("imageWidth", 1199, "annotation_image_dimensions_mismatch"),
    ("imageHeight", 1200, "annotation_image_dimensions_mismatch"),
    ("imageWidth", 1200.0, "annotation_image_dimensions_not_integer"),
    ("imagePath", "other-image.jpeg", "annotation_image_path_mismatch"),
    ("imagePath", "../synthetic-region.jpeg", "annotation_image_path_not_basename"),
    ("imagePath", "folder\\synthetic-region.jpeg", "annotation_image_path_not_basename"),
])
def test_image_pairing(annotation, identity, key, value, code):
    annotation[key] = value
    rejected(annotation, identity, code)


@pytest.mark.parametrize("value,code", [
    (float("nan"), "coordinate_not_finite"),
    (float("inf"), "coordinate_not_finite"),
    (float("-inf"), "coordinate_not_finite"),
    (True, "coordinate_not_numeric"),
    ("42", "coordinate_not_numeric"),
    (-0.0000001, "coordinate_outside_image"),
    (1200.0000001, "coordinate_outside_image"),
])
def test_bad_coordinates_are_rejected_without_clipping(annotation, identity, value, code):
    annotation["shapes"][0]["points"][0][0] = value
    rejected(annotation, identity, code)


@pytest.mark.parametrize("points,code", [
    ([[1, 1], [1, 2]], "polygon_requires_three_points"),
    ([[1, 1], [4, 1], [2, 4], [1, 1]], "polygon_repeated_vertex"),
    ([[1, 1], [4, 4], [1, 4], [4, 1]], "polygon_nonadjacent_edge_intersection"),
    ([[0, 0], [6, 0], [6, 6], [3, 0], [0, 6]], "polygon_nonadjacent_edge_intersection"),
    ([[0, 0], [6, 0], [3, 0], [3, 5]], "polygon_adjacent_edge_overlap"),
    ([[0, 0], [3, 0], [6, 0]], "polygon_adjacent_edge_overlap"),
    ([[0, 0], [0, 3], [0, 6]], "polygon_adjacent_edge_overlap"),
    ([[0, 0], [6, 0], [6, 6], [0, 6], [0, 3], [6, 3]], "polygon_nonadjacent_edge_intersection"),
])
def test_polygon_crossings_contacts_and_degeneracy(points, code):
    with pytest.raises(GeometryRejection, match=code):
        validate_polygon(points, 10, 10)


def test_adjacent_collinear_forward_points_are_valid():
    assert validate_polygon([[0, 0], [3, 0], [6, 0], [6, 6], [0, 6]], 10, 10)


def test_polygon_inside_image_but_outside_rectangle_rejected(annotation, identity):
    annotation["shapes"][1]["points"][0] = [119, 100]
    rejected(annotation, identity, "polygon_outside_source_rectangle")


def test_boundary_points_and_full_image_bbox_are_valid(annotation, identity):
    annotation["shapes"][0]["points"] = [[1200, 800], [0, 0]]
    annotation["shapes"][1]["points"] = [[0, 0], [1200, 0], [1200, 800], [0, 800]]
    receipt = derive(annotation, identity)
    assert receipt["normalized_bbox"] == [0, 0, 1000, 1000]
    assert receipt["roundtrip_checks"]["absolute_edge_error_pixels"] == [0, 0, 0, 0]


@pytest.mark.parametrize("modification,code", [
    ("extra_shape", "unsupported_shape_count"),
    ("missing_shape", "unsupported_shape_count"),
    ("two_rectangles", "requires_one_rectangle_and_one_polygon"),
    ("different_label", "shape_literal_label_mismatch"),
    ("inactive_label", "shape_label_not_active_in_source_table"),
    ("nonempty_group", "group_id_semantics_unsupported"),
    ("extra_corner", "rectangle_requires_two_corners"),
    ("zero_width", "bbox_degenerate_or_reversed"),
])
def test_nonunique_or_unbound_source_regions(annotation, identity, modification, code):
    if modification == "extra_shape":
        annotation["shapes"].append(copy.deepcopy(annotation["shapes"][1]))
    elif modification == "missing_shape":
        annotation["shapes"].pop()
    elif modification == "two_rectangles":
        annotation["shapes"][1]["shape_type"] = "rectangle"
    elif modification == "different_label":
        annotation["shapes"][1]["label"] = "other class"
    elif modification == "inactive_label":
        for shape in annotation["shapes"]:
            shape["label"] = "Synthetic source class"
    elif modification == "nonempty_group":
        for shape in annotation["shapes"]:
            shape["group_id"] = 3
    elif modification == "extra_corner":
        annotation["shapes"][0]["points"].append([500, 500])
    elif modification == "zero_width":
        annotation["shapes"][0]["points"][1][0] = 120.25
    rejected(annotation, identity, code)


@pytest.mark.parametrize("normalized,code", [
    ([1, 1, 1, 5], "normalized_bbox_collapsed_or_reversed"),
    ([1, 5, 9, 5], "normalized_bbox_collapsed_or_reversed"),
    ([4, 1, 2, 5], "normalized_bbox_collapsed_or_reversed"),
    ([0, 0, 1001, 1000], "normalized_bbox_not_integer_grid"),
    ([0.0, 0, 1, 1], "normalized_bbox_not_integer_grid"),
    ([False, 0, 1, 1], "normalized_bbox_not_integer_grid"),
])
def test_normalized_bbox_collapse_and_grid_validation(normalized, code):
    with pytest.raises(GeometryRejection, match=code):
        validate_normalized_bbox(normalized)


@pytest.mark.parametrize("width,height,box", [
    (1000, 1000, [0.1, 0.1, 0.100000001, 0.100000002]),
    (3213, 2397, [101.731, 240.123, 3000.921, 2380.432]),
    (3, 7, [0, 0, 3, 7]),
    (1000, 1000, [math.nextafter(100, 0), math.nextafter(200, 0), math.nextafter(300, math.inf), math.nextafter(400, math.inf)]),
    (1000, 1000, [math.nextafter(100, math.inf), math.nextafter(200, math.inf), math.nextafter(300, 0), math.nextafter(400, 0)]),
])
def test_quantization_is_outward_even_for_near_grid_edges(width, height, box):
    normalized = normalize_bbox(box, width, height)
    assert normalized[0] < normalized[2] and normalized[1] < normalized[3]
    checks = roundtrip_checks(box, normalized, width, height)
    assert checks["outward_coverage"] and checks["strict_one_unit_error_bound"]
    assert inverse_normalized_bbox(normalized, width, height) == checks["inverse_pixel_bbox"]


def test_wrong_quantization_cannot_pass_roundtrip():
    with pytest.raises(GeometryRejection, match="normalized_bbox_not_source_derived"):
        roundtrip_checks([0.1, 0.1, 0.2, 0.2], [0, 0, 2, 2], 1000, 1000)


@pytest.mark.parametrize("field", ["normalized_bbox", "raw_shapes", "annotation_canonical_sha256", "source_shape_label", "contract", "image_identity"])
def test_stored_success_does_not_make_tampered_receipt_valid(annotation, identity, field):
    receipt = derive(annotation, identity)
    receipt[field] = "tampered"
    with pytest.raises(GeometryRejection, match="localization_receipt_mismatch"):
        validate_localization_receipt(annotation, receipt, ["synthetic source class"], identity)


def test_unchosen_source_fields_are_bound_and_original_values_not_sanitized(annotation, identity):
    receipt = derive(annotation, identity)
    annotation["flags"]["new_original_field"] = True
    with pytest.raises(GeometryRejection, match="localization_receipt_mismatch"):
        validate_localization_receipt(annotation, receipt, ["synthetic source class"], identity)
    annotation["flags"]["nonfinite"] = math.nan
    rejected(annotation, identity, "annotation_not_finite_json")


def test_image_identity_change_cannot_be_reused(annotation, identity):
    receipt = derive(annotation, identity)
    identity["byte_sha256"] = "3" * 64
    with pytest.raises(GeometryRejection, match="localization_receipt_mismatch"):
        validate_localization_receipt(annotation, receipt, ["synthetic source class"], identity)


def test_contract_is_fresh_and_explicit_about_quality_limits():
    first = geometry_contract()
    assert first["medical_accuracy"] == "not_established_by_coordinate_roundtrip"
    first["version"] = "tampered"
    assert geometry_contract()["version"] == "btxrd-single-source-box-1"


def test_full_source_audit_checks_each_shape_before_single_pair_filter(annotation, identity):
    annotation["shapes"].extend(copy.deepcopy(annotation["shapes"]))
    annotation["shapes"][2]["points"] = [[1, 1], [1, 5]]
    annotation["shapes"][3]["points"] = [[1, 1], [4, 4], [1, 4], [4, 1]]
    audit = audit_annotation_geometry(annotation, 1200, 800, ["synthetic source class"], image_identity=identity)
    assert audit["shape_count"] == 4 and audit["all_source_shapes_checked"]
    assert len(audit["all_shape_results"]) == 4
    assert [r["valid"] for r in audit["all_shape_results"]] == [True, True, False, False]
    assert audit["geometry_errors"] == [
        {"shape_index": 2, "code": "bbox_degenerate_or_reversed"},
        {"shape_index": 3, "code": "polygon_nonadjacent_edge_intersection"},
    ]
    assert audit["multiple_shapes_instance_pairing"] == "not_inferred"
    assert not audit["single_box_recipe_passed"]
    rejected(annotation, identity, "unsupported_shape_count")


def test_multi_pair_individual_geometry_valid_does_not_imply_recipe_pass(annotation, identity):
    annotation["shapes"].extend(copy.deepcopy(annotation["shapes"]))
    audit = audit_annotation_geometry(annotation, 1200, 800, ["synthetic source class"], image_identity=identity)
    assert audit["source_geometry_valid"] and not audit["single_box_recipe_passed"]
    assert not audit["medical_accuracy_verified"]
    rejected(annotation, identity, "unsupported_shape_count")


def test_full_shape_audit_continues_on_image_binding_failure(annotation, identity):
    identity["exif_orientation"] = 6
    annotation["shapes"][1]["points"][0] = [math.nan, 100]
    audit = audit_annotation_geometry(annotation, 1200, 800, ["synthetic source class"], image_identity=identity)
    codes = [r["code"] for r in audit["geometry_errors"]]
    assert "unsupported_exif_orientation" in codes
    assert "annotation_not_finite_json" in codes
    assert "coordinate_not_finite" in codes
    assert len(audit["all_shape_results"]) == 2
    assert audit["annotation_canonical_sha256"] is None


def test_optional_decoded_dimensions_are_bound(annotation, identity):
    identity["width"] = 1000
    identity["height"] = 800
    rejected(annotation, identity, "image_identity_dimensions_mismatch")


def test_receipt_comparison_does_not_treat_boolean_as_integer(annotation, identity):
    receipt = derive(annotation, identity)
    # Python dict equality considers False == 0; canonical receipt validation must not.
    receipt["shape_indices"]["rectangle"] = False
    with pytest.raises(GeometryRejection, match="localization_receipt_mismatch"):
        validate_localization_receipt(annotation, receipt, ["synthetic source class"], identity)
