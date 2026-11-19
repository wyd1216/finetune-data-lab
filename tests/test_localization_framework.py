"""Fictional source geometry and spatial preprocessing counterexamples."""
import copy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from finetune_data_lab.localization_framework import (
    configure_localization_profile, load_localization_cases, reference_pixels,
    validate_localization_box, validate_pixel_identity, validate_localization_batch,
)
from finetune_data_lab.localization_geometry import derive_localization


def source_values():
    annotation = {"imageWidth": 1200, "imageHeight": 800, "imagePath": "fictional.jpeg", "shapes": [
        {"shape_type": "rectangle", "label": "fictional", "points": [[120.25, 80.5], [960.75, 640.25]], "group_id": None},
        {"shape_type": "polygon", "label": "fictional", "points": [[140, 100], [900, 100], [800, 620]], "group_id": None}]}
    identity = {"image_format": "JPEG", "image_path": "fictional.jpeg", "exif_orientation": None}
    receipt = derive_localization(annotation, 1200, 800, ["fictional"], image_identity=identity,
                                  annotation_sha256="a" * 64)
    return annotation, receipt, json.dumps(receipt["normalized_bbox"])


def test_actual_source_coordinate_frame_and_outward_quantization_survive_full_resize():
    annotation, receipt, answer = source_values()
    before = copy.deepcopy(receipt)
    result = validate_localization_box(receipt, annotation, 1200, 800, answer)
    assert result["normalized_bbox"] == [100, 100, 801, 801]
    assert result["affine_xy"]["scale"] == [896 / 1200, 896 / 800]
    assert result["source_bbox_in_processed_space"] == pytest.approx([120.25 * 896 / 1200,
        80.5 * 896 / 800, 960.75 * 896 / 1200, 640.25 * 896 / 800])
    assert result["normalized_bbox_in_processed_space"] == pytest.approx([89.6, 89.6, 717.696, 717.696])
    assert all(error <= limit for error, limit in zip(result["absolute_edge_error_pixels"],
                                                     result["one_unit_error_bound_pixels"], strict=True))
    assert receipt == before


@pytest.mark.parametrize("case,match", [("dimensions", "dimensions"), ("axes", "axes"),
    ("quantization", "quantization"), ("boolean", "quantization"), ("inverse", "inverse"),
    ("negative", "bounds"), ("nonfinite", "coordinates")])
def test_incorrect_geometry_is_rejected_before_framework_use(case, match):
    annotation, receipt, answer = source_values()
    if case == "dimensions":
        receipt["image_width"], receipt["image_height"] = 800, 1200
    elif case == "axes":
        x1, y1, x2, y2 = receipt["pixel_bbox"]
        receipt["pixel_bbox"] = [y1, x1, y2, x2]
    elif case == "quantization":
        receipt["normalized_bbox"] = [101, 101, 800, 800]
        answer = json.dumps(receipt["normalized_bbox"])
    elif case == "boolean":
        answer = "[true,100,801,801]"
    elif case == "inverse":
        receipt["roundtrip_checks"]["inverse_pixel_bbox"][0] += 5
    elif case == "negative":
        annotation["shapes"][0]["points"][0][0] = -0.1
    else:
        annotation["shapes"][0]["points"][0][0] = float("nan")
    with pytest.raises(ValueError, match=match):
        validate_localization_box(receipt, annotation, 1200, 800, answer)


def test_binary_float_grid_boundary_uses_source_contract_exact_arithmetic():
    annotation, _, _ = source_values()
    annotation["shapes"][0]["points"] = [[120.0, 80.5], [960.0, 640.0]]
    receipt = derive_localization(annotation, 1200, 800, ["fictional"],
        image_identity={"image_format": "JPEG", "image_path": "fictional.jpeg", "exif_orientation": 1})
    answer = json.dumps(receipt["normalized_bbox"])
    assert validate_localization_box(receipt, annotation, 1200, 800, answer)["normalized_bbox"] == [100, 100, 800, 800]


class PilBackend:
    pass


class FictionalProcessor(PilBackend):
    do_pan_and_scan = False
    def __init__(self):
        self.config = {"size": {"width": 896, "height": 896}, "do_resize": True, "do_convert_rgb": True,
            "do_rescale": True, "do_normalize": True, "resample": 2, "rescale_factor": 1 / 255,
            "image_mean": [0.5] * 3, "image_std": [0.5] * 3}
    def to_dict(self):
        return copy.deepcopy(self.config)


@pytest.mark.parametrize("channel_container", [list, tuple])
def test_explicit_profile_preserves_source_resolution_until_processor_resize(channel_container):
    processor = SimpleNamespace(image_processor=FictionalProcessor(), image_do_pan_and_scan=False)
    processor.image_processor.config["image_mean"] = channel_container([0.5] * 3)
    processor.image_processor.config["image_std"] = channel_container([0.5] * 3)
    cases = [{"geometry": {"original_size": {"width": 1200, "height": 800}}},
             {"geometry": {"original_size": {"width": 600, "height": 700}}}]
    report = configure_localization_profile(processor, cases)
    assert processor.image_max_pixels == 960000 and processor.image_min_pixels == 1
    assert report["framework_pre_resize"]["enabled"] is False
    assert report["full_image_resize_only"] is True


def test_real_processor_tuple_container_does_not_relax_normalization_values():
    processor = SimpleNamespace(image_processor=FictionalProcessor(), image_do_pan_and_scan=False)
    processor.image_processor.config["image_mean"] = (0.5, 0.5, 0.5)
    processor.image_processor.config["image_std"] = (0.5, 0.5, 1.0)
    with pytest.raises(ValueError, match="fixed full-image"):
        configure_localization_profile(processor, [{"geometry": {"original_size": {"width": 1200, "height": 800}}}])


@pytest.mark.parametrize("case", ["crop", "padding", "rotation", "pan", "framework_pan", "size", "resize", "normalization"])
def test_processor_profile_rejects_spatial_transforms_or_changed_normalization(case):
    processor = SimpleNamespace(image_processor=FictionalProcessor(), image_do_pan_and_scan=False)
    image = processor.image_processor
    if case in {"crop", "padding", "rotation", "pan"}:
        setattr(image, {"crop": "do_center_crop", "padding": "do_pad", "rotation": "do_rotate", "pan": "do_pan_and_scan"}[case], True)
    elif case == "framework_pan":
        processor.image_do_pan_and_scan = True
    elif case == "size":
        image.config["size"] = {"height": 896, "width": 448}
    elif case == "resize":
        image.config["do_resize"] = False
    else:
        image.config["image_std"] = [1.0] * 3
    with pytest.raises(ValueError):
        configure_localization_profile(processor, [{"geometry": {"original_size": {"width": 1200, "height": 800}}}])


def gradient_jpeg(path):
    yy, xx = np.indices((80, 120))
    rgb = np.stack([(xx * 2) % 255, (yy * 3) % 255, (xx + yy * 2) % 255], axis=-1).astype(np.uint8)
    Image.fromarray(rgb).save(path, quality=95)


@pytest.mark.parametrize("transform", ["flip", "rotate", "axis_swap", "crop_pad", "missing", "nonfinite"])
def test_actual_pixels_catch_spatial_changes_even_at_correct_final_shape(tmp_path, transform):
    path = tmp_path / "fictional.jpeg"
    gradient_jpeg(path)
    expected = reference_pixels(path, FictionalProcessor())
    assert validate_pixel_identity(expected.copy(), expected)["independent_full_resize_pixels_verified"]
    if transform == "flip":
        actual = expected[:, :, ::-1]
    elif transform == "rotate":
        actual = np.rot90(expected, axes=(1, 2))
    elif transform == "axis_swap":
        actual = expected.transpose(0, 2, 1)
    elif transform == "crop_pad":
        actual = np.pad(expected[:, 10:-10, 10:-10], ((0, 0), (10, 10), (10, 10)))
    elif transform == "missing":
        actual = expected[:, :448, :]
    else:
        actual = expected.copy()
        actual[0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        validate_pixel_identity(actual, expected)


def test_portable_loader_binds_annotation_bytes_jpeg_dimensions_and_answer(tmp_path):
    annotation, receipt, answer = source_values()
    annotation.update(imageWidth=120, imageHeight=80)
    for shape in annotation["shapes"]:
        shape["points"] = [[v / 10 for v in p] for p in shape["points"]]
    annotation_raw = json.dumps(annotation).encode()
    annotation_sha = hashlib.sha256(annotation_raw).hexdigest()
    gradient_jpeg(tmp_path / "fictional.jpeg")
    image_sha = hashlib.sha256((tmp_path / "fictional.jpeg").read_bytes()).hexdigest()
    (tmp_path / "fictional.json").write_bytes(annotation_raw)
    receipt = derive_localization(annotation, 120, 80, ["fictional"], annotation_sha256=annotation_sha,
        image_identity={"image_format": "JPEG", "exif_orientation": None, "image_path": "fictional.jpeg"})
    answer = json.dumps(receipt["normalized_bbox"])
    image = {"path": "fictional.jpeg", "sha256": image_sha}
    source = {"id": "source", "images": [image], "metadata": {"image_integrity": [{"width": 120, "height": 80}],
        "localization_annotation": {"path": "fictional.json", "sha256": annotation_sha}}}
    sample = {"id": "sample", "evidence_id": "source", "split": "train", "images": [image],
        "qa": {"answer": answer}, "supervision": {"geometry_receipt": receipt}}
    (tmp_path / "sources.jsonl").write_text(json.dumps(source) + "\n")
    (tmp_path / "accepted.jsonl").write_text(json.dumps(sample) + "\n")
    (tmp_path / "trl").mkdir()
    adapter = {"images": ["fictional.jpeg"], "completion": [{"content": [{"type": "text", "text": answer}]}]}
    (tmp_path / "trl/train.jsonl").write_text(json.dumps(adapter) + "\n")
    cases = load_localization_cases(tmp_path, "trl", 10)
    assert len(cases) == 1 and cases[0]["geometry"]["original_size"] == {"width": 120, "height": 80}
    (tmp_path / "fictional.json").write_bytes(annotation_raw + b" ")
    with pytest.raises(ValueError, match="annotation identity"):
        load_localization_cases(tmp_path, "trl", 10)


def test_batch_pixels_bind_each_actual_image_order_and_count(tmp_path):
    first, second = tmp_path / "first.jpeg", tmp_path / "second.jpeg"
    gradient_jpeg(first)
    with Image.open(first) as image:
        image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(second, quality=95)
    processor = SimpleNamespace(image_processor=FictionalProcessor())
    cases = [{"sample_id": str(index), "image_path": path, "image_sha256": str(index) * 64,
              "annotation_sha256": "a" * 64, "geometry": {"axes_verified": True}}
             for index, path in enumerate((first, second))]
    pixels = np.stack([reference_pixels(c["image_path"], processor.image_processor) for c in cases])
    class ActualTensor:
        def __init__(self, values):
            self.values = values
        def detach(self):
            return self
        def cpu(self):
            return self
        def float(self):
            return self
        def numpy(self):
            return self.values
    result = validate_localization_batch({"pixel_values": ActualTensor(pixels)}, processor, cases, {})
    assert result["samples"] == 2 and all(r["independent_full_resize_pixels_verified"] for r in result["rows"])
    with pytest.raises(ValueError, match="whole-image resize"):
        validate_localization_batch({"pixel_values": ActualTensor(pixels[::-1])}, processor, cases, {})
    with pytest.raises(ValueError, match="exactly one tensor"):
        validate_localization_batch({"pixel_values": ActualTensor(pixels[:1])}, processor, cases, {})
