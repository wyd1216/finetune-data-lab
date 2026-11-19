"""Synthetic schema-7 source-reference packages; never clinical acceptance."""
import copy
import hashlib
import json
from pathlib import Path
import shutil

import pytest

import test_localization_pipeline as fixtures
from finetune_data_lab import detection_export as export, localization
from finetune_data_lab.detection_pipeline import build_detection_dataset
from finetune_data_lab.source_detection import QUESTION
from finetune_data_lab.supervision_audit import audit_supervision


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def put(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n")


def put_rows(path, value):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in value))


def rehash(root):
    manifest = read(root / "manifest.json")
    manifest["artifacts"] = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*") if p.is_file() and p != root / "manifest.json"}
    put(root / "manifest.json", manifest)


def snapshot(root):
    return {p.relative_to(root).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def package(tmp_path, monkeypatch):
    source, index = fixtures.material(tmp_path, monkeypatch)
    absence = tmp_path / "absence-audit"
    audit_supervision(index, absence)
    localization.build_localization_dataset(index, tmp_path / "positive", target=2)
    parent = tmp_path / "positive/dataset"
    before = {root: snapshot(root) for root in (source, index, absence, parent)}
    import socket
    import finetune_data_lab.pipeline as pipeline
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: pytest.fail("unexpected DNS"))
    monkeypatch.setattr(pipeline, "make_runner", lambda *a, **k: pytest.fail("unexpected model inference"))
    result = build_detection_dataset(parent, index, tmp_path / "detection", absence_audit=absence,
        positive_target=2, negative_target=1)
    for root, expected in before.items():
        assert snapshot(root) == expected
    return tmp_path / "detection/dataset", parent, source, index, absence, result


def test_mixed_package_rederives_both_states_parent_geometry_and_adapters(package):
    root, parent, _, _, _, result = package
    report = export.verify_detection_export(root)
    assert result["status"] == "complete" and result["accepted_count"] == 3
    assert report["schema_version"] == 7 and report["reference_counts"] == {"present": 2, "absent": 1}
    assert report["counts"] == {"train": 3, "validation": 0, "test": 0}
    assert report["supervision_rederived"] and report["positive_parent_verified"]
    accepted = rows(root / "accepted.jsonl")
    original_samples = {s["id"]: s for s in rows(parent / "accepted.jsonl")}
    assert {s["qa"]["question"] for s in accepted} == {QUESTION}
    for sample in accepted:
        assert len(sample["images"]) == 1 and sample["split"] == "train" and "judgment" not in sample
        supervision = sample["supervision"]
        if supervision["reference_state"] == "present":
            original = original_samples[supervision["parent_sample_id"]]
            assert supervision["geometry_receipt"] == original["supervision"]["geometry_receipt"]
            assert sample["images"][0]["path"].startswith("positive_reference/images/")
            assert json.loads(sample["qa"]["answer"])["bbox"] == [83, 100, 750, 800]
        else:
            assert sample["qa"]["answer"] == '{"state":"no_target"}'
            assert "geometry_receipt" not in supervision and "annotation_sha256" not in supervision
            assert set(supervision["source_reference"]["original_presence_flags"].values()) == {"0"}
    assert len(list((root / "images").glob("*.jpeg"))) == 1
    assert len(list((root / "positive_reference/images").glob("*.jpeg"))) == 2
    for adapter in ("trl", "llamafactory"):
        assert (root / adapter / "validation.jsonl").read_bytes() == b""
        assert (root / adapter / "test.jsonl").read_bytes() == b""
    trl, lf = rows(root / "trl/train.jsonl"), rows(root / "llamafactory/train.jsonl")
    for sample, trow, lrow in zip(accepted, trl, lf, strict=True):
        assert trow["prompt"][0]["content"] == [{"type": "image"}, {"type": "text", "text": QUESTION}]
        assert trow["completion"][0]["content"] == [{"type": "text", "text": sample["qa"]["answer"]}]
        assert lrow["conversations"] == [{"from": "human", "value": "<image>" + QUESTION}, {"from": "gpt", "value": sample["qa"]["answer"]}]
        assert trow["images"] == lrow["images"] == [sample["images"][0]["path"]]


def test_portable_verification_needs_no_external_parent_index_audit_or_source_and_is_readonly(package):
    root, parent, source, index, absence, _ = package
    expected = export.verify_detection_export(root)
    for path in (parent.parent, source.parent, index.parent, absence):
        shutil.rmtree(path)
    before = snapshot(root)
    assert export.verify_detection_export(root) == expected
    assert snapshot(root) == before


@pytest.mark.parametrize("mutation", ["localized", "abstain", "null_bbox", "legacy_array", "question_label", "reference_state"])
def test_resigned_normal_supervision_cannot_be_replaced_by_present_abstain_or_leaked_labels(package, mutation):
    root, *_ = package
    values = rows(root / "accepted.jsonl")
    sample = next(s for s in values if s["supervision"]["reference_state"] == "absent")
    if mutation == "localized":
        sample["qa"]["answer"] = '{"state":"localized","bbox":[0,0,1000,1000]}'
    elif mutation == "abstain":
        sample["qa"]["answer"] = '{"state":"abstain"}'
    elif mutation == "null_bbox":
        sample["qa"]["answer"] = '{"state":"no_target","bbox":null}'
    elif mutation == "legacy_array":
        sample["qa"]["answer"] = '[0,0,1000,1000]'
    elif mutation == "question_label":
        sample["qa"]["question"] += " 来源标签normal；tumor=0。"
    else:
        sample["supervision"]["reference_state"] = "present"
    put_rows(root / "accepted.jsonl", values)
    rehash(root)
    with pytest.raises(ValueError, match="supervision differ"):
        export.verify_detection_export(root)


def test_original_normal_wrong_jpeg_cannot_be_hidden_by_resigning_package_hashes(package):
    root, *_ = package
    image = next((root / "images").glob("*.jpeg"))
    image.write_bytes(next((root / "positive_reference/images").glob("*.jpeg")).read_bytes())
    rehash(root)
    with pytest.raises(ValueError, match="hash mismatch|bytes/pixels/dimensions"):
        export.verify_detection_export(root)


def test_resigned_source_normal_to_tumor_class_cannot_override_original_table(package):
    root, *_ = package
    values = rows(root / "sources.jsonl")
    normal = next(r for r in values if r["metadata"]["annotation_class"] == "normal")
    normal["metadata"]["annotation_class"] = "benign"
    normal["metadata"]["original_labels"]["tumor"] = "1"
    normal["metadata"]["original_labels"]["benign"] = "1"
    put_rows(root / "sources.jsonl", values)
    rehash(root)
    with pytest.raises(ValueError, match="sources/supervision differ"):
        export.verify_detection_export(root)


def test_resigned_parent_answer_cannot_override_original_geometry(package):
    root, *_ = package
    parent = root / "positive_reference"
    values = rows(parent / "accepted.jsonl")
    values[0]["qa"]["answer"] = '[0,0,1000,1000]'
    put_rows(parent / "accepted.jsonl", values)
    rehash(parent)
    rehash(root)
    with pytest.raises(ValueError, match="receipt differs|original annotation geometry"):
        export.verify_detection_export(root)


def test_recursive_schema7_parent_is_rejected_without_recursive_dispatch(package):
    root, *_ = package
    path = root / "positive_reference/manifest.json"
    value = read(path); value["schema_version"] = 7; put(path, value)
    rehash(root)
    with pytest.raises(ValueError, match="nonrecursive schema-6"):
        export.verify_detection_export(root)


@pytest.mark.parametrize("mutation", ["split", "trl_labels", "lf_bbox", "selection", "coverage", "report", "extra_image", "implementation"])
def test_exact_recomputation_rejects_resigned_splits_leaks_counts_and_selections(package, mutation):
    root, *_ = package
    if mutation == "split":
        values = rows(root / "accepted.jsonl"); values[0]["split"] = "test"; put_rows(root / "accepted.jsonl", values)
    elif mutation == "trl_labels":
        values = rows(root / "trl/train.jsonl"); values[0]["prompt"][0]["content"].append({"type": "text", "text": "参考框[83,100,750,800]"})
        put_rows(root / "trl/train.jsonl", values)
    elif mutation == "lf_bbox":
        values = rows(root / "llamafactory/train.jsonl"); values[0]["conversations"][1]["value"] = '[83,100,750,800]'
        put_rows(root / "llamafactory/train.jsonl", values)
    elif mutation in ("selection", "coverage", "implementation"):
        path = root / "manifest.json"; value = read(path)
        if mutation == "selection":
            value["metadata"]["selection"]["negative_source_ids"] = []
        elif mutation == "coverage":
            value["metadata"]["source_coverage"]["patient_count"] = 3
        else:
            from finetune_data_lab.storage import digest
            value["metadata"]["execution_request"]["implementation_sha256"]["detection_export"] = "0" * 64
            value["metadata"]["config_fingerprint"] = digest(value["metadata"]["execution_request"])
        put(path, value)
    elif mutation == "report":
        path = root / "report.json"; value = read(path); value["reference_counts"]["absent"] = 1000; put(path, value)
    else:
        (root / "images/untracked.jpeg").write_bytes(b"synthetic extra image")
    rehash(root)
    with pytest.raises(ValueError):
        export.verify_detection_export(root)


def test_symlink_directory_is_rejected_even_if_target_bytes_match(package, tmp_path):
    root, *_ = package
    images = root / "images"
    elsewhere = tmp_path / "normal-images"
    images.rename(elsewhere)
    images.symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        export.verify_detection_export(root)


def test_existing_destination_is_not_replaced_and_rejected_export_keeps_inputs(package):
    root, parent, *_ = package
    before = snapshot(root)
    with pytest.raises(FileExistsError):
        export.export_detection([], [], root, read(root / "manifest.json")["metadata"], positive_package=parent)
    assert snapshot(root) == before


def test_coherently_resigned_boolean_count_cannot_impersonate_integer_metadata(package):
    root, *_ = package
    path = root / "manifest.json"; value = read(path)
    value["metadata"]["negative_count"] = True
    put(path, value)
    path = root / "report.json"; value = read(path)
    value["metadata"]["negative_count"] = True
    put(path, value)
    rehash(root)
    with pytest.raises(ValueError, match="count type/value"):
        export.verify_detection_export(root)


def test_benchmark_overlap_with_unselected_source_blocks_whole_dataset_group(package, tmp_path):
    root, parent, source, index, absence, _ = package
    from finetune_data_lab.storage import digest
    build_detection_dataset(parent, index, tmp_path / "subset", absence_audit=absence, positive_target=1, negative_target=1)
    root = tmp_path / "subset/dataset"
    selected = {r["source_id"] for r in rows(root / "sources.jsonl")}
    unselected = next(r for r in rows(source / "source_annotations.jsonl") if r["source_id"] not in selected)
    info = unselected["image"]["integrity"]
    benchmark = {"images": [{"sha256": info["sha256"], "pixel_sha256": info["pixel_sha256"]}]}
    path = root / "manifest.json"; value = read(path)
    value["metadata"]["benchmark_manifest"] = benchmark
    value["metadata"]["execution_request"]["benchmark_manifest_sha256"] = digest(benchmark)
    value["metadata"]["config_fingerprint"] = digest(value["metadata"]["execution_request"])
    put(path, value)
    rehash(root)
    with pytest.raises(ValueError, match="complete original source group"):
        export.verify_detection_export(root)
