from copy import deepcopy

from PIL import Image
import pytest

from finetune_data_lab import btxrd, btxrd_findings as findings
from finetune_data_lab.findings_facts import assess
from finetune_data_lab.quality import inspect_image
from finetune_data_lab.storage import write_json


@pytest.fixture
def paired(tmp_path):
    image = tmp_path / "test.jpeg"
    annotation = tmp_path / "test.json"
    with Image.new("RGB", (90, 90)) as original:
        original.save(image)
    data = {"imagePath": image.name, "imageWidth": 90, "imageHeight": 90, "shapes": [
        {"shape_type": "rectangle", "label": "osteosarcoma", "group_id": None,
         "points": [[1.2, 1.2], [90.0, 70.9]]},
        {"shape_type": "polygon", "label": "osteosarcoma", "group_id": None,
         "points": [[18.7, 18.4], [60.8, 18.4], [60.8, 55.5], [18.7, 55.5]]},
    ]}
    write_json(annotation, data)
    row = {"source_id": "fixture", "source_group": btxrd.GROUP_ID, "image_id": image.name, "table_row": 2,
           "license": "cc-by-4.0", "source_url": btxrd.PUBLIC_URL,
           "image": {"path": f"images/{image.name}", "integrity": inspect_image(image)},
           "region_annotation": {"path": f"annotations/{annotation.name}", "sha256": findings._sha(annotation)},
           "original_labels": {"osteosarcoma": "1"}}
    return row, image, annotation, data


def test_float_contained_polygon_and_loose_box_are_supported(paired):
    row, image, annotation, _ = paired
    record = findings.audit_sample(row, "osteosarcoma", image, annotation)
    assert record["status"] == "eligible"
    assert record["geometry"]["pixel_bbox"] == [1.2, 1.2, 90.0, 70.9]
    assert record["geometry"]["shape_indices"] == {"rectangle": 0, "polygon": 1}
    assert [f["thirds"] for f in record["facts"]] == [["middle"], ["upper", "middle"]]
    assert all(f["concept"] == "bone lesion" for f in record["facts"])
    assert assess(record["template"], record["facts"])["accepted"]


@pytest.mark.parametrize("fault,code", [("wrong_label", "shape_literal_label_mismatch"),
     ("out_of_box", "polygon_outside_source_rectangle"), ("wrong_image", "annotation_image_dimensions_mismatch")])
def test_contour_binding_fails_closed(paired, fault, code):
    row, image, annotation, data = paired
    if fault == "wrong_label":
        data["shapes"][1]["label"] = "other mt"
    elif fault == "out_of_box":
        data["shapes"][1]["points"][0][0] = 0.5
    else:
        data["imageWidth"] = 91
    write_json(annotation, data)
    with pytest.raises(ValueError, match="differs from frozen source"):
        findings.audit_sample(row, "osteosarcoma", image, annotation)
    row["region_annotation"]["sha256"] = findings._sha(annotation)
    record = findings.audit_sample(row, "osteosarcoma", image, annotation)
    assert record["status"] == "quarantined" and record["reason"] == code


@pytest.mark.parametrize("text", ["A 2 cm bone lesion is centered in the middle third of the image.",
    "A bone lesion is centered in the right middle third of the image.",
    "Osteosarcoma is centered in the middle third of the image."])
def test_unsupported_modifiers_and_diagnosis_fail(paired, text):
    row, image, annotation, _ = paired
    record = findings.audit_sample(row, "osteosarcoma", image, annotation)
    response = deepcopy(record["template"])
    response["sentences"][0]["text"] = text
    assert not assess(response, record["facts"])["accepted"]


def test_lesion_extent_cannot_replace_annotation_extent(paired):
    row, image, annotation, _ = paired
    record = findings.audit_sample(row, "osteosarcoma", image, annotation)
    response = deepcopy(record["template"])
    response["sentences"][1]["text"] = "The bone lesion spans the upper and middle thirds of the image."
    assert not assess(response, record["facts"])["accepted"]
