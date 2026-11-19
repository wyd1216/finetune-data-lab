"""Synthetic source-relative references; no medical accuracy/model calls."""
import hashlib
import json
from pathlib import Path

import pytest

import test_localization_benchmark as fixtures
from finetune_data_lab import detection_benchmark as detection
from finetune_data_lab import localization_benchmark as localization


def material(tmp_path, monkeypatch, *, shape="multiple", **kwargs):
    original = fixtures.parent_package(tmp_path, monkeypatch, shape=shape, **kwargs)
    parent = tmp_path / "localization-reference"
    localization.prepare_localization_benchmark(original, parent)
    return parent


def snapshot(parent):
    return {path: (path.read_bytes(), path.stat().st_mtime_ns)
            for path in parent.rglob("*") if path.is_file()}


def test_contract_is_positive_only_evaluation_and_never_training_or_specificity():
    value = detection.contract()
    assert value["purpose"] == "evaluation_only" and value["declared_schema"] == 7
    assert value["parent_version"] == localization.VERSION
    assert value["reference_state_counts"] == {"present": 11, "absent": 0, "unresolved": 0}
    assert value["training_samples_created"] == 0
    assert not value["specificity_established"] and not value["btxrd_medical_accuracy_established"]
    assert value["independent_medical_validation"] == "not_established"
    assert "pediatric wrist" in value["target_scope"]
    assert "audit/scoring only" in value["model_input_policy"]
    assert len(value["implementation_sha256"]) == len(value["parent_loader_implementation_sha256"]) == 64


def test_keeps_original_geometry_pixels_source_identity_patient_scope_and_all_roles(tmp_path, monkeypatch):
    parent = material(tmp_path, monkeypatch)
    before = snapshot(parent)
    old = localization.load_localization_references(parent)
    calibration = detection.load_detection_references(parent)
    holdout = detection.load_detection_references(parent, "holdout")
    assert len(calibration) == 3 and len(holdout) == 8
    assert len({r["source_patient_id"] for r in calibration + holdout}) == 11
    assert not {r["patient_group"] for r in calibration} & {r["patient_group"] for r in holdout}
    parent_rows = fixtures.read_refs(parent)
    excluded = [r for r in parent_rows if not r["eligible"]]
    assert len(parent_rows) == 12 and len(excluded) == 1
    assert excluded[0]["source_patient_id"] not in {r["source_patient_id"] for r in calibration + holdout}
    assert excluded[0]["excluded_reasons"] == ["multiple_bonelesion_objects"]
    assert len([r for r in parent_rows if r["split"] == "calibration"]) == 4
    assert len([r for r in parent_rows if r["split"] == "holdout"]) == 8
    sha = hashlib.sha256((parent / "manifest.json").read_bytes()).hexdigest()
    for prior, new in zip(old, calibration):
        assert {key: new[key] for key in prior if key != "id"} == {key: value for key, value in prior.items() if key != "id"}
        assert new["id"] == "graz-source-detection-1-" + prior["id"]
        assert new["parent_reference_id"] == prior["id"]
        assert new["parent_manifest_sha256"] == new["source_evidence"]["parent_manifest_sha256"] == sha
        assert new["reference_state"] == "present" and new["target_scope"] == detection.TARGET_SCOPE
        assert new["reference_bbox"] == [125, 100, 500, 500]
        assert new["source_pixel_bbox"] == [2.0, 2.0, 8.0, 10.0]
        assert Path(new["image"]).is_absolute() and Path(new["image"]).is_relative_to(parent)
        assert new["source_evidence"]["source_class"] == "bonelesion"
        assert new["source_evidence"]["source_annotation_sha256"] == prior["reference_only"]["source_annotation_sha256"]
        assert new["source_evidence"]["original_image"] == new["original_image"]
        assert new["original_image"]["native_pixel_digest_version"] == "png-u16be-gray-v1"
        assert all(type(x) is int for x in new["reference_bbox"])
    assert snapshot(parent) == before


@pytest.mark.parametrize("mutation", ["bbox", "bbox_bool", "patient", "split", "promote_multi"])
def test_rehashed_derived_parent_cannot_change_reference_or_patients(tmp_path, monkeypatch, mutation):
    parent = material(tmp_path, monkeypatch)
    rows = fixtures.read_refs(parent)
    ref = next(r for r in rows if r["eligible"])
    if mutation == "bbox":
        ref["reference_bbox"] = [0, 0, 1000, 1000]
    elif mutation == "bbox_bool":
        ref["reference_bbox"][0] = False
    elif mutation == "patient":
        ref["source_patient_id"] = "99999"
    elif mutation == "split":
        ref["split"] = "holdout"
    else:
        rows[0]["eligible"] = True
        rows[0]["excluded_reasons"] = []
    (parent / "references.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    fixtures.rehash(parent)
    with pytest.raises(ValueError, match="rederivation"):
        detection.load_detection_references(parent, "holdout")


@pytest.mark.parametrize("target", ["original_annotation", "original_png", "source_csv", "patient_selection"])
def test_raw_source_rehash_tamper_rejected_even_when_requesting_other_split(tmp_path, monkeypatch, target):
    parent = material(tmp_path, monkeypatch)
    source = parent / "source_reference"
    raw_ref = json.loads((source / "references.json").read_text())[0]  # excluded calibration still fully audited
    if target == "original_annotation":
        path = source / raw_ref["original_annotation_path"]
        value = json.loads(path.read_text())
        value["objects"] = []
        path.write_text(json.dumps(value))
    elif target == "original_png":
        path = source / raw_ref["original_image_path"]
        path.write_bytes(path.read_bytes() + b"changed")
    elif target == "source_csv":
        path = source / "source/metadata/graz-dataset.csv"
        path.write_bytes(path.read_bytes() + b"changed")
    else:
        path = source / "source/selection.json"
        value = json.loads(path.read_text())
        value["selected"].reverse()
        path.write_text(json.dumps(value))
    fixtures.rehash(parent)
    with pytest.raises(ValueError):
        detection.load_detection_references(parent, "holdout")


@pytest.mark.parametrize("shape", ["single", "crossing"])
def test_other_eligible_counts_or_missing_geometry_do_not_replace_fixed_multi_profile(tmp_path, monkeypatch, shape):
    parent = material(tmp_path, monkeypatch, shape=shape)
    with pytest.raises(ValueError, match="fixed twelve-patient"):
        detection.load_detection_references(parent)


def test_missing_source_never_becomes_absent_or_unresolved_reference(tmp_path, monkeypatch):
    parent = material(tmp_path, monkeypatch, failed=True)
    with pytest.raises(ValueError, match="fixed twelve-patient"):
        detection.load_detection_references(parent)


def test_only_named_split_no_new_files_network_or_models(tmp_path, monkeypatch):
    parent = material(tmp_path, monkeypatch)
    import socket
    import finetune_data_lab.pipeline as pipeline
    def fail(*args, **kwargs):
        pytest.fail("read-only reference adapter attempted acquisition or inference")
    monkeypatch.setattr(socket, "getaddrinfo", fail)
    monkeypatch.setattr(pipeline, "make_runner", fail)
    before = snapshot(parent)
    result = detection.load_detection_references(parent)
    assert {r["reference_state"] for r in result} == {"present"}
    assert snapshot(parent) == before
    with pytest.raises(ValueError, match="calibration or holdout"):
        detection.load_detection_references(parent, "all")
