"""Only synthetic GRAZ archive fixtures; never a medical accuracy benchmark."""
import copy
import hashlib
import json
from pathlib import Path
import shutil

import pytest

import test_graz_benchmark as fixtures
from finetune_data_lab import graz_benchmark
from finetune_data_lab.localization_benchmark import (
    load_localization_references,
    prepare_localization_benchmark,
    verify_localization_benchmark,
)
from finetune_data_lab.storage import digest


def parent_package(tmp_path, monkeypatch, *, shape="single", **kwargs):
    first = sorted((str(i) for i in range(1, 14)), key=lambda p: digest(["graz-bonelesion-patients-1", 42, p]))[0]
    original_encoded = fixtures.encoded
    count = 0

    def encoded(value):
        nonlocal count
        if isinstance(value, dict) and "size" in value and "objects" in value:
            count += 1
            if str(count) == first:
                value = copy.deepcopy(value)
                if shape == "multiple":
                    value["objects"].append(copy.deepcopy(value["objects"][0]))
                    value["objects"][1]["points"]["exterior"] = [[9, 2], [13, 2], [11, 10]]
                elif shape == "crossing":
                    # Nonzero signed area passes the old visibility-only check;
                    # a new localization reference must reject its self crossing.
                    value["objects"][0]["points"]["exterior"] = [[2, 2], [8, 10], [2, 10], [8, 2], [12, 6]]
        return original_encoded(value)

    with monkeypatch.context() as context:
        context.setattr(fixtures, "encoded", encoded)
        raw = fixtures.make_raw(tmp_path, **kwargs)
    parent = tmp_path / "parent-reference"
    graz_benchmark.prepare_graz_benchmark(raw, parent, synthetic_fixture=True)
    return parent


def read_refs(root):
    return [json.loads(line) for line in (root / "references.jsonl").read_text().splitlines()]


def rehash(root):
    path = root / "manifest.json"
    value = json.loads(path.read_text())
    value["artifacts"] = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*") if p.is_file() and p != path}
    path.write_text(json.dumps(value))


def test_single_polygon_references_rederive_and_keep_fixed_patient_split(tmp_path, monkeypatch):
    parent = parent_package(tmp_path, monkeypatch)
    before = {p:p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    output = tmp_path / "new-localization"
    report = prepare_localization_benchmark(parent, output)
    assert report["status"] == "prepared" and report["purpose"] == "evaluation_only" and report["valid"]
    assert report["validation_mode"] == "synthetic_fixture"
    assert report["reference_rows"] == report["eligible_rows"] == 12
    assert report["eligible_by_split"] == {"calibration": 4, "holdout": 8}
    assert report["source_patient_count"] == report["source_examination_count"] == 12
    assert report["model_calls"] == report["network_requests"] == 0
    assert not report["legacy_visibility_scores_reused"]
    refs = read_refs(output)
    for reference in refs:
        assert reference["source_pixel_bbox"] == [2.0, 2.0, 8.0, 10.0]
        assert reference["reference_bbox"] == [125, 100, 500, 500]
        assert reference["patient_group"].endswith(":" + reference["source_patient_id"])
        assert reference["study_number"] == "1"
        assert not Path(reference["image"]).is_absolute()
        assert reference["reference_only"]["source_annotation_sha256"]
        assert reference["reference_only"]["geometry_receipts"][0]["roundtrip_checks"]["strict_one_unit_error_bound"]
    assert all(p.read_bytes() == raw for p, raw in before.items())
    assert verify_localization_benchmark(output) == report


def test_original_multi_object_patient_is_excluded_without_union_or_replacement(tmp_path, monkeypatch):
    parent = parent_package(tmp_path, monkeypatch, shape="multiple")
    output = tmp_path / "new-localization"
    report = prepare_localization_benchmark(parent, output)
    assert report["reference_rows"] == 12 and report["eligible_rows"] == 11
    assert report["eligible_by_split"] == {"calibration": 3, "holdout": 8}
    refs = read_refs(output)
    first = refs[0]
    assert first["split"] == "calibration" and not first["eligible"]
    assert first["reference_bbox"] is first["source_pixel_bbox"] is None
    assert first["excluded_reasons"] == ["multiple_bonelesion_objects"]
    assert len(first["reference_only"]["original_bonelesion_objects"]) == 2
    assert len(first["reference_only"]["geometry_receipts"]) == 2
    assert len(load_localization_references(output)) == 3
    assert len(load_localization_references(output, "holdout")) == 8


def test_strict_geometry_adds_rejection_without_claiming_medical_error(tmp_path, monkeypatch):
    parent = parent_package(tmp_path, monkeypatch, shape="crossing")
    output = tmp_path / "new-localization"
    report = prepare_localization_benchmark(parent, output)
    assert report["eligible_rows"] == 11
    assert report["excluded_reasons"] == {"invalid_original_polygon:polygon_nonadjacent_edge_intersection": 1}
    assert report["btxrd_medical_accuracy"] == "not_established"


def test_load_only_eligible_single_split_with_contained_absolute_display_paths(tmp_path, monkeypatch):
    parent = parent_package(tmp_path, monkeypatch, shape="multiple")
    output = tmp_path / "new-localization"
    prepare_localization_benchmark(parent, output)
    refs = load_localization_references(output, "holdout")
    assert len(refs) == 8
    assert all(r["eligible"] and r["split"] == "holdout" and Path(r["image"]).is_absolute() for r in refs)
    assert all(Path(r["image"]).is_file() and Path(r["image"]).is_relative_to(output) for r in refs)
    with pytest.raises(ValueError, match="calibration or holdout"):
        load_localization_references(output, "all")


def test_copied_parent_is_self_sufficient_after_original_removed(tmp_path, monkeypatch):
    parent = parent_package(tmp_path, monkeypatch)
    output = tmp_path / "new-localization"
    expected = prepare_localization_benchmark(parent, output)
    shutil.rmtree(parent)
    relocated = tmp_path / "relocated"
    output.rename(relocated)
    assert verify_localization_benchmark(relocated) == expected
    assert all(Path(r["image"]).is_relative_to(relocated) for r in load_localization_references(relocated))


@pytest.mark.parametrize("mutation", ["bbox", "bbox_float", "patient", "split", "eligible", "polygon", "annotation_hash", "receipt", "dimensions"])
def test_rehash_cannot_replace_source_derived_localization_reference(tmp_path, monkeypatch, mutation):
    parent = parent_package(tmp_path, monkeypatch)
    output = tmp_path / "new-localization"
    prepare_localization_benchmark(parent, output)
    refs = read_refs(output)
    ref = refs[0]
    if mutation == "bbox":
        ref["reference_bbox"] = [0, 0, 1000, 1000]
    elif mutation == "bbox_float":
        ref["reference_bbox"][0] = float(ref["reference_bbox"][0])
    elif mutation == "patient":
        ref["source_patient_id"] = "99999"
    elif mutation == "split":
        ref["split"] = "holdout"
    elif mutation == "eligible":
        ref["eligible"] = 1  # Python's True == 1 must not bypass canonical comparison.
    elif mutation == "polygon":
        ref["reference_only"]["original_bonelesion_objects"][0]["points"]["exterior"][0][0] += 1
    elif mutation == "annotation_hash":
        ref["reference_only"]["source_annotation_sha256"] = "a" * 64
    elif mutation == "receipt":
        ref["reference_only"]["geometry_receipts"][0]["roundtrip_checks"]["outward_coverage"] = 1
    else:
        ref["width"], ref["height"] = ref["height"], ref["width"]
    (output / "references.jsonl").write_text("".join(json.dumps(r) + "\n" for r in refs))
    # Also rewrite the freely editable summary, leaving original source intact.
    report = json.loads((output / "preparation.json").read_text())
    report["references_sha256"] = digest(refs)
    (output / "preparation.json").write_text(json.dumps(report))
    rehash(output)
    with pytest.raises(ValueError, match="rederivation"):
        verify_localization_benchmark(output)


@pytest.mark.parametrize("target", ["original_png", "original_annotation", "display", "parent_csv", "parent_selection"])
def test_rehashed_parent_corruption_requires_raw_archive_rederivation(tmp_path, monkeypatch, target):
    parent = parent_package(tmp_path, monkeypatch)
    output = tmp_path / "new-localization"
    prepare_localization_benchmark(parent, output)
    copied = output / "source_reference"
    raw_ref = json.loads((copied / "references.json").read_text())[0]
    if target == "original_png":
        path = copied / raw_ref["original_image_path"]
        path.write_bytes(path.read_bytes() + b"corruption")
    elif target == "original_annotation":
        path = copied / raw_ref["original_annotation_path"]
        value = json.loads(path.read_text()); value["objects"] = []
        path.write_text(json.dumps(value))
    elif target == "display":
        path = copied / "images" / raw_ref["image_name"]
        path.write_bytes(b"not an image")
    elif target == "parent_csv":
        path = copied / "source/metadata/graz-dataset.csv"
        path.write_bytes(path.read_bytes() + b"corruption")
    else:
        path = copied / "source/selection.json"
        value = json.loads(path.read_text()); value["selected"].reverse()
        path.write_text(json.dumps(value))
    rehash(output)
    with pytest.raises(ValueError):
        verify_localization_benchmark(output)


def test_missing_reference_is_retained_and_never_promoted_to_clinical_negative(tmp_path, monkeypatch):
    parent = parent_package(tmp_path, monkeypatch, failed=True)
    output = tmp_path / "new-localization"
    report = prepare_localization_benchmark(parent, output)
    assert report["reference_rows"] == 12 and report["eligible_rows"] == 11
    first = read_refs(output)[0]
    assert not first["eligible"] and first["reference_bbox"] is None
    assert "original_acquisition_incomplete" in first["excluded_reasons"]
    assert report["clinical_specificity"] is None


@pytest.mark.parametrize("placement", ["inside", "same", "ancestor"])
def test_overlapping_output_cannot_write_into_or_around_original_parent(tmp_path, monkeypatch, placement):
    parent = parent_package(tmp_path, monkeypatch)
    destination = {"inside": parent / "new", "same": parent, "ancestor": tmp_path}[placement]
    before = {p:p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    with pytest.raises((ValueError, FileExistsError)):
        prepare_localization_benchmark(parent, destination)
    assert all(p.read_bytes() == raw for p, raw in before.items())


def test_atomic_no_overwrite_and_symlink_rejection(tmp_path, monkeypatch):
    parent = parent_package(tmp_path, monkeypatch)
    output = tmp_path / "new-localization"
    prepare_localization_benchmark(parent, output)
    with pytest.raises(FileExistsError):
        prepare_localization_benchmark(parent, output)
    path = output / "unexpected-link"
    path.symlink_to(parent / "preparation.json")
    with pytest.raises(ValueError, match="symlinks"):
        verify_localization_benchmark(output)


def test_undeclared_or_missing_artifact_is_rejected(tmp_path, monkeypatch):
    parent = parent_package(tmp_path, monkeypatch)
    output = tmp_path / "new-localization"
    prepare_localization_benchmark(parent, output)
    (output / "extra.json").write_text("{}")
    with pytest.raises(ValueError, match="inventory"):
        verify_localization_benchmark(output)


def test_local_preparation_performs_no_network_model_or_training_calls(tmp_path, monkeypatch):
    parent = parent_package(tmp_path, monkeypatch)
    import socket
    import finetune_data_lab.pipeline as pipeline
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: pytest.fail("unexpected network"))
    monkeypatch.setattr(pipeline, "make_runner", lambda *a, **kw: pytest.fail("unexpected inference"))
    result = prepare_localization_benchmark(parent, tmp_path / "new-localization")
    assert result["model_calls"] == result["network_requests"] == 0
