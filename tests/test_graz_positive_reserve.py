"""Clearly synthetic PNG/annotation controls, not medical truth or live acceptance."""
import copy
import io
import json

import numpy as np
from PIL import Image
import pytest

from finetune_data_lab.graz_positive_reserve import derive_positive_reference, finalize_references, _inventory, _commit


def source(patient="10", stem="synthetic-a", offset=0):
    image = io.BytesIO()
    Image.fromarray((np.arange(64, dtype=np.uint16).reshape(8, 8) * 1000 + offset).astype(np.uint16)).save(image, format="PNG")
    selected = {"patient_id": patient, "patient_group": "graz:synthetic:patient:" + patient,
        "study_number": "1", "filestem": stem, "source_csv_row": {"patient_id": patient},
        "prior_annotation_probe": False}
    annotation = {"size": {"width": 8, "height": 8}, "objects": [{"classTitle": "bonelesion",
        "points": {"exterior": [[1, 1], [5, 1], [5, 6], [1, 6]], "interior": []}}]}
    return selected, image.getvalue(), annotation


def production(images=None):
    return json.dumps({"images": images or [{"sha256": "a" * 64, "pixel_sha256": "b" * 64}],
        "provenance": {"kind": "synthetic_fixture_only"}}).encode()


def derived(patient="10", stem="synthetic-a", offset=0):
    selected, image, annotation = source(patient, stem, offset)
    return derive_positive_reference(selected, image, json.dumps(annotation).encode())[0]


def test_original_polygon_extrema_not_clinical_label():
    row = finalize_references([derived()], production())[0]
    assert row["reference_bbox"] == [125, 125, 625, 750]
    assert row["reference_state"] == "present" and row["reference_eligible"]
    assert row["medical_truth_verified"] is row["model_evaluated"] is False
    assert "malignancy" not in row and row["partition"] == "evaluation_reserve"


@pytest.mark.parametrize("count", [0, 2])
def test_missing_or_multiple_objects_never_yield_negative_or_union(count):
    selected, image, ann = source()
    ann["objects"] *= count
    row, _ = derive_positive_reference(selected, image, json.dumps(ann).encode())
    row = finalize_references([row], production())[0]
    assert not row["reference_eligible"] and row["reference_state"] is None and row["reference_bbox"] is None


@pytest.mark.parametrize("points", [
    [[1, 1], [5, 6], [5, 1], [1, 6]],
    [[1, 1], [5, 1], [5, 6], [5, 1], [1, 6]],
    [[-1, 1], [5, 1], [5, 6]],
])
def test_invalid_original_polygon_cannot_become_reference(points):
    selected, image, ann = source()
    ann["objects"][0]["points"]["exterior"] = points
    try:
        row, _ = derive_positive_reference(selected, image, json.dumps(ann).encode())
    except ValueError:
        return  # structurally invalid evidence stops acquisition rather than inventing truth
    row = finalize_references([row], production())[0]
    assert not row["reference_eligible"] and row["reference_state"] is None


def test_pairing_size_mismatch_blocks():
    selected, image, ann = source()
    ann["size"]["width"] = 9
    with pytest.raises(ValueError, match="dimensions"):
        derive_positive_reference(selected, image, json.dumps(ann).encode())


def test_overlap_blocks_entire_source_patient_not_only_matching_image():
    a, b = derived(), derived(stem="synthetic-b", offset=7)
    identity = {"sha256": a["display_receipt"]["original"]["sha256"]}
    rows = finalize_references([a, b], production([identity]))
    assert all(not row["reference_eligible"] for row in rows)
    assert all(row["reference_state"] is None for row in rows)


def test_cross_patient_duplicates_quarantine_all_connected_patients():
    a, b, c = derived(), derived(patient="11", stem="synthetic-b"), derived(patient="11", stem="synthetic-c", offset=5)
    rows = finalize_references([a, b, c], production())
    assert all(not row["reference_eligible"] for row in rows)
    assert all("patient_has_duplicate_acquired_image_identity" in row["excluded_reasons"] for row in rows)


def test_valid_distinct_source_patients_do_not_invent_absent_references():
    rows = finalize_references([derived(), derived(patient="11", stem="b", offset=42)], production())
    assert [row["reference_state"] for row in rows] == ["present", "present"]


def test_decisions_do_not_modify_original_reference_rows():
    raw = [derived()]
    before = copy.deepcopy(raw)
    finalize_references(raw, production())
    assert raw == before


def test_existing_artifact_is_not_silently_repaired(tmp_path):
    path = tmp_path / "raw" / "synthetic.bin"
    _commit(path, b"synthetic")
    before = path.stat().st_mtime_ns
    _commit(path, b"synthetic")
    assert path.stat().st_mtime_ns == before
    with pytest.raises(ValueError, match="overwrite"):
        _commit(path, b"changed")


def test_inventory_rejects_symlinks(tmp_path):
    (tmp_path / "real").write_bytes(b"synthetic")
    (tmp_path / "alias").symlink_to("real")
    with pytest.raises(ValueError, match="symlink"):
        _inventory(tmp_path)
