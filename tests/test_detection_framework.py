"""Synthetic source JPEGs verify both positive and no-target preprocessing."""
import copy
import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from finetune_data_lab import framework_validation as fv
from finetune_data_lab.detection_framework import (
    configure_detection_profile, load_detection_cases, reference_pixels, validate_detection_batch,
)
from finetune_data_lab.localization_geometry import derive_localization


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


def processor():
    return SimpleNamespace(image_processor=FictionalProcessor(), image_do_pan_and_scan=False)


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def put_rows(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(value) + "\n" for value in values))


def make_package(root):
    root.mkdir()
    yy, xx = np.indices((80, 120))
    pixels = np.stack([(xx * 2) % 255, (yy * 3) % 255, (xx + yy * 2) % 255], axis=-1).astype(np.uint8)
    images = []
    for name, data in (("positive.jpeg", pixels), ("normal.jpeg", pixels[:, ::-1])):
        path = root / name
        Image.fromarray(data).save(path, quality=95)
        images.append({"path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    annotation = {"imageWidth": 120, "imageHeight": 80, "imagePath": "positive.jpeg", "shapes": [
        {"shape_type": "rectangle", "label": "fictional", "points": [[12.25, 8.5], [96.75, 64.25]], "group_id": None},
        {"shape_type": "polygon", "label": "fictional", "points": [[14, 10], [90, 10], [80, 62]], "group_id": None}]}
    annotation_raw = json.dumps(annotation).encode()
    annotation_sha = hashlib.sha256(annotation_raw).hexdigest()
    (root / "positive.json").write_bytes(annotation_raw)
    receipt = derive_localization(annotation, 120, 80, ["fictional"], annotation_sha256=annotation_sha,
        image_identity={"image_format": "JPEG", "exif_orientation": None, "image_path": "positive.jpeg"})
    answers = [json.dumps({"state": "localized", "bbox": receipt["normalized_bbox"]}, separators=(",", ":")),
               '{"state":"no_target"}']
    records, samples = [], []
    for index, image in enumerate(images):
        metadata = {"image_integrity": [{"width": 120, "height": 80}]}
        supervision = {"kind": "source_detection", "reference_state": "present" if index == 0 else "absent"}
        if index == 0:
            metadata["localization_annotation"] = {"path": "positive.json", "sha256": annotation_sha}
            supervision.update(annotation_sha256=annotation_sha, geometry_receipt=receipt)
        records.append({"id": str(index), "images": [image], "metadata": metadata})
        samples.append({"id": "sample-" + str(index), "evidence_id": str(index), "split": "train", "images": [image],
            "qa": {"question": "Locate the source-defined target or explicitly return no target.", "answer": answers[index]},
            "supervision": supervision})
    put(root / "manifest.json", {"schema_version": 7, "metadata": {"supervision_mode": "source_detection"}})
    put_rows(root / "sources.jsonl", records)
    put_rows(root / "accepted.jsonl", samples)
    refresh_adapters(root)
    return root


def refresh_adapters(root):
    samples = rows(root / "accepted.jsonl")
    trl, factory = [], []
    for sample in samples:
        question, answer = sample["qa"]["question"], sample["qa"]["answer"]
        paths = [image["path"] for image in sample["images"]]
        trl.append({"prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}],
            "completion": [{"role": "assistant", "content": [{"type": "text", "text": answer}]}], "images": paths})
        factory.append({"conversations": [{"from": "human", "value": "<image>" + question},
            {"from": "gpt", "value": answer}], "images": paths})
    put_rows(root / "trl/train.jsonl", trl)
    put_rows(root / "llamafactory/train.jsonl", factory)


@pytest.mark.parametrize("framework", ["trl", "llamafactory"])
def test_mixed_source_states_preserve_adapter_order_without_inventing_negative_geometry(tmp_path, framework):
    package = make_package(tmp_path / "package")
    cases = load_detection_cases(package, framework, 20)
    assert [case["state"] for case in cases] == ["localized", "no_target"]
    assert cases[0]["geometry"]["normalized_bbox"] == [102,106,807,804]
    assert cases[0]["geometry"]["quantization_verified"]
    assert set(cases[1]["geometry"]) == {"original_size", "processed_size"}
    assert "annotation_sha256" not in cases[1]
    profile = configure_detection_profile(processor(), cases)
    assert profile["full_image_resize_only"] and profile["framework_pre_resize"]["enabled"] is False
    assert profile["version"] == "medgemma-whole-image-source-detection-1"


@pytest.mark.parametrize("failure,match", [
    ("missing_image", "No such file"), ("changed_image", "JPEG hash"), ("dimensions", "dimensions"),
    ("rotated", "unrotated"), ("answer_box", "quantization"), ("annotation_bytes", "annotation identity"),
    ("negative_receipt", "must not include"), ("negative_annotation", "must not include"),
    ("null_target", "nonlocalization"), ("abstain_target", "Unsupported"), ("alias_target", "object"),
    ("mode", "source_detection"), ("duplicate_image", "unique one-image"), ("wrong_source", "association"),
])
def test_source_or_coordinate_errors_fail_before_framework_preprocessing(tmp_path, failure, match):
    package = make_package(tmp_path / "package")
    accepted, sources = rows(package / "accepted.jsonl"), rows(package / "sources.jsonl")
    if failure == "missing_image":
        (package / "normal.jpeg").unlink()
    elif failure == "changed_image":
        (package / "normal.jpeg").write_bytes((package / "positive.jpeg").read_bytes())
    elif failure == "dimensions":
        sources[1]["metadata"]["image_integrity"][0]["width"] = 121
    elif failure == "rotated":
        path = package / "normal.jpeg"
        with Image.open(path) as image:
            exif = image.getexif(); exif[274] = 6
            image.save(path, exif=exif)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        accepted[1]["images"][0]["sha256"] = sources[1]["images"][0]["sha256"] = digest
    elif failure == "answer_box":
        answer = json.loads(accepted[0]["qa"]["answer"]); answer["bbox"][0] += 1
        accepted[0]["qa"]["answer"] = json.dumps(answer, separators=(",", ":"))
    elif failure == "annotation_bytes":
        path = package / "positive.json"; path.write_bytes(path.read_bytes() + b" ")
    elif failure == "negative_receipt":
        accepted[1]["supervision"]["geometry_receipt"] = None
    elif failure == "negative_annotation":
        sources[1]["metadata"]["localization_annotation"] = None
    elif failure == "null_target":
        accepted[1]["qa"]["answer"] = '{"state":"no_target","bbox":null}'
    elif failure == "abstain_target":
        accepted[1]["qa"]["answer"] = '{"state":"abstain"}'
    elif failure == "alias_target":
        accepted[1]["qa"]["answer"] = "null"
    elif failure == "mode":
        put(package / "manifest.json", {"schema_version": 7, "metadata": {"supervision_mode": "source_localization"}})
    elif failure == "duplicate_image":
        accepted[1]["images"] = copy.deepcopy(accepted[0]["images"])
    elif failure == "wrong_source":
        accepted[1]["evidence_id"] = "0"
    put_rows(package / "accepted.jsonl", accepted)
    put_rows(package / "sources.jsonl", sources)
    refresh_adapters(package)
    with pytest.raises((ValueError, FileNotFoundError), match=match):
        load_detection_cases(package, "trl", 20)


@pytest.mark.parametrize("framework", ["trl", "llamafactory"])
@pytest.mark.parametrize("change", ["answer", "prompt", "swap_images"])
def test_adapter_cannot_change_complete_state_answer_or_image_association(tmp_path, framework, change):
    package = make_package(tmp_path / "package")
    path = package / framework / "train.jsonl"
    values = rows(path)
    if change == "swap_images":
        values[1]["images"] = values[0]["images"]
    elif framework == "trl":
        values[1]["completion" if change == "answer" else "prompt"][0]["content"][-1]["text"] = "changed"
    else:
        values[1]["conversations"][1 if change == "answer" else 0]["value"] = "changed"
    put_rows(path, values)
    with pytest.raises(ValueError, match="changed|association"):
        load_detection_cases(package, framework, 20)


@pytest.mark.parametrize("flag", ["do_center_crop", "do_pad", "do_rotate", "do_flip", "do_pan_and_scan"])
def test_no_target_still_requires_whole_image_spatial_profile(tmp_path, flag):
    package = make_package(tmp_path / "package")
    negative_case = load_detection_cases(package, "trl", 20)[1:]
    proc = processor()
    setattr(proc.image_processor, flag, True)
    with pytest.raises(ValueError, match="forbids"):
        configure_detection_profile(proc, negative_case)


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


def test_batch_checks_all_images_and_separately_reports_only_positive_geometry(tmp_path):
    package = make_package(tmp_path / "package")
    cases = load_detection_cases(package, "trl", 20)
    proc = processor()
    profile = configure_detection_profile(proc, cases)
    pixels = np.stack([reference_pixels(case["image_path"], proc.image_processor) for case in cases])
    report = validate_detection_batch({"pixel_values": ActualTensor(pixels)}, proc, cases, profile)
    assert report["state_counts"] == {"localized": 1, "no_target": 1}
    assert report["all_image_pixel_checks"] == 2 and report["positive_source_geometry_checks"] == 1
    assert report["abstain_supervision"] == 0
    assert report["rows"][0]["source_geometry_verified"] is True
    assert report["rows"][1]["source_geometry_verified"] is False
    assert "normalized_bbox" not in report["rows"][1]
    changed = pixels.copy()
    changed[1] = np.pad(changed[1, :, 10:-10, 10:-10], ((0,0),(10,10),(10,10)))
    with pytest.raises(ValueError, match="whole-image resize"):
        validate_detection_batch({"pixel_values": ActualTensor(changed)}, proc, cases, profile)
    with pytest.raises(ValueError, match="exactly one tensor"):
        validate_detection_batch({"pixel_values": ActualTensor(pixels[:1])}, proc, cases, profile)


@pytest.mark.parametrize("failure", ["positive_bbox_masked", "negative_state_masked", "prompt_supervised", "answer_truncated"])
def test_entire_positive_and_no_target_json_answers_need_correct_supervision_boundaries(failure):
    answers = ['{"state":"localized","bbox":[102,106,807,804]}', '{"state":"no_target"}']
    prompt, eos = [1, 10000, 2], 10001
    expected = [(prompt, [ord(c) for c in answer] + [eos]) for answer in answers]
    ids = [p + a for p, a in expected]
    labels = [[-100] * len(p) + a for p, a in expected]
    attention = [[1] * len(row) for row in ids]
    assert fv.validate_token_rows(ids, labels, attention, expected, {10000}, {eos})["answer_boundary_verified"]
    if failure == "positive_bbox_masked":
        labels[0][len(prompt) + answers[0].index("102")] = -100
    elif failure == "negative_state_masked":
        labels[1][len(prompt) + answers[1].index("no_target")] = -100
    elif failure == "prompt_supervised":
        labels[1][0] = 1
    else:
        ids[1].pop(); labels[1].pop(); attention[1].pop()
    with pytest.raises(ValueError, match="boundary|truncation"):
        fv.validate_token_rows(ids, labels, attention, expected, {10000}, {eos})


def test_schema7_worker_configures_profile_before_framework_setup(tmp_path, monkeypatch):
    package = make_package(tmp_path / "package")
    proc = processor()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda _: None))
    monkeypatch.setattr(fv, "_load_processor", lambda _: proc)
    fixtures = tmp_path / "fixtures"
    monkeypatch.setattr(fv, "_synthetic_package", lambda _: fixtures)
    def checker(path, processor, limit, **kwargs):
        assert processor.image_max_pixels == 9600 and processor.image_min_pixels == 1
        return ({"truncated": bool(kwargs)}, [], 2)
    monkeypatch.setattr(fv, "_trl_check", checker)
    def check_batch(batch, *args):
        if batch["truncated"]:
            raise ValueError("truncation detected")
        return {"padding_tokens": 1}
    monkeypatch.setattr(fv, "_check_batch", check_batch)
    monkeypatch.setattr(fv, "_check_order", lambda _: None)
    monkeypatch.setattr(fv, "_processor_hashes", lambda _: {})
    monkeypatch.setattr(fv, "_versions", lambda: {})
    monkeypatch.setattr("finetune_data_lab.detection_framework.validate_detection_batch",
                        lambda *args: {"state_counts": {"localized": 1, "no_target": 1}})
    result = fv.run_worker("trl", package, tmp_path, 20, tmp_path)
    assert result["real_export"]["source_detection"]["state_counts"] == {"localized": 1, "no_target": 1}
    assert "localization_geometry" not in result["real_export"]
    assert result["model_weights_loaded"] is result["training_started"] is False
