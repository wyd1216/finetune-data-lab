import pytest

from finetune_data_lab import btxrd
from finetune_data_lab.btxrd_report import derive
from finetune_data_lab.btxrd_report_scale import render


@pytest.fixture
def source_row():
    raw = dict.fromkeys(btxrd.COLUMNS, "0")
    raw |= dict.fromkeys(("femur", "lower limb", "frontal", "osteosarcoma", "malignant", "tumor"), "1")
    raw["image_id"] = "IMG000001.jpeg"
    row = {"source_id": "source", "image": "images/IMG000001.jpeg", "image_sha256": "sha-image",
           "split": "train", "fact_group": "fact", "findings": "A bone lesion is present.",
           "report_source": "synthetic_annotation_llm"}
    source = {"source_id": row["source_id"], "table_row": 2, "original_labels": raw}
    evidence = {"source_id": row["source_id"], "image": row["image"], "image_identity": {"sha256": row["image_sha256"]},
        "source_url": btxrd.PUBLIC_URL, "source_group": btxrd.GROUP_ID, "license": "cc-by-4.0",
        "annotation": "annotations/IMG000001.json", "annotation_sha256": "sha-label",
        "geometry": {"source_shape_label": "osteosarcoma", "image_width": 100, "image_height": 100,
            "pixel_bbox": [10.0, 0.0, 30.0, 20.0], "normalized_bbox": [100, 0, 300, 200],
            "polygon_points": [[10.0, 0.0], [30.0, 0.0], [30.0, 20.0]],
            "shape_indices": {"rectangle": 0, "polygon": 1}},
        "facts": [{"kind": "center", "concept": "bone lesion", "thirds": ["upper"], "id": "f1"}],
        "measurements": {"contour_pixels_by_third": [120, 0, 0], "contour_raster_area_px": 120}}
    return row, evidence, source


def test_image_only_report_and_source_labels_keep_their_evidence_scope(source_row):
    row, evidence, source = source_row
    report, labels, receipt = derive(row, evidence, source)
    assert report["findings"] == row["findings"]
    assert report["report"] == "Findings: A bone lesion is present.\nImpression: Bone lesion centered in the upper third of the image."
    assert "osteosarcoma" not in report["report"]
    assert "osteosarcoma" in labels["source_reference"]["impression"]
    assert labels["image_level"]["anatomy"] == ["femur"]
    assert labels["lesion_annotation"]["lesion_anatomy"] is None
    assert labels["lesion_annotation"]["physical_size_mm"] is None
    assert labels["lesion_annotation"]["contour_pixels_by_image_third"] == {"upper": 120, "middle": 0, "lower": 0}
    assert receipt["impression_fact_ids"] == ["f1"]


def test_reference_subtype_must_be_linked_to_the_marked_lesion(source_row):
    row, evidence, source = source_row
    evidence["geometry"]["source_shape_label"] = "other mt"
    with pytest.raises(ValueError, match="binding mismatch"):
        derive(row, evidence, source)


def test_scale_report_uses_projection_and_image_grid_with_source_geometry(source_row):
    row, evidence, source = source_row
    record = row | evidence
    report, labels, receipt = render(record, "osteosarcoma", source)
    assert report["impression"] == "Bone lesion centered in the upper row, image-left column of this frontal radiograph."
    assert "Recorded anatomy includes the femur." in report["findings"]
    assert "osteosarcoma" not in report["report"]
    assert labels["lesion_annotation"]["patient_laterality"] is None
    assert labels["lesion_annotation"]["lesion_anatomy"] is None
    assert labels["lesion_annotation"]["contour_bounds_xyxy_px"] == [10.0, 0.0, 30.0, 20.0]
    assert labels["lesion_annotation"]["contour_area_image_fraction"] == 0.012
    assert receipt["source_table_columns"] == ["frontal", "lower limb", "femur"]
