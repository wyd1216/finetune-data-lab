"""Exercise production annotation rules on synthetic inputs, without any I/O."""

import json

from finetune_data_lab import btxrd_instances, chestxdet
from finetune_data_lab.localization_geometry import GeometryRejection
from finetune_data_lab.source_detection import parse_detection_answer


def examples():
    identity = {"image_format": "JPEG", "image_path": "synthetic.jpeg"}
    rectangle = {"shape_type": "rectangle", "points": [[10, 10], [30, 40]], "label": "fixture"}
    polygon = {"shape_type": "polygon", "points": [[12, 12], [28, 12], [20, 38]], "label": "fixture"}

    def regions(*shapes):
        annotation = {
            "imagePath": identity["image_path"], "imageWidth": 100, "imageHeight": 100,
            "shapes": list(shapes),
        }
        return btxrd_instances.instances(annotation, 100, 100, ["fixture"], identity)

    paired = regions(rectangle, polygon)
    findings, impression = btxrd_instances.report(paired)
    answer = json.dumps({"state": "localized", "bbox": paired[0]["normalized_bbox"]}, separators=(",", ":"))
    try:
        regions(rectangle)
    except GeometryRejection as exc:
        missing_polygon = exc.code
    else:
        raise AssertionError("Unpaired rectangle accepted")
    try:
        chestxdet.derive({"syms": [], "boxes": [], "polygons": []}, 100, 100, "label")
    except ValueError as exc:
        empty_labels = str(exc)
    else:
        raise AssertionError("Empty source assertions accepted")
    return {
        "findings": findings,
        "impression": impression,
        "detection": parse_detection_answer(answer),
        "explicit_control": parse_detection_answer('{"state":"no_target"}'),
        "missing_polygon": missing_polygon,
        "empty_labels": empty_labels,
    }


if __name__ == "__main__":
    print(json.dumps(examples(), indent=2))
