"""Synthetic counterexamples for the RRG package/receipt boundary."""
import pytest

from finetune_data_lab.rrg import (
    export_visual_report,
    file_sha,
    jsonl,
    verify_report_release,
)
from finetune_data_lab.storage import read_json, write_json


def seal(root, splits, *, version="synthetic", **extra):
    manifest = root / "manifest.json"
    files = {p.relative_to(root).as_posix(): file_sha(p) for p in root.rglob("*")
             if p.is_file() and p != manifest}
    write_json(manifest, {"version": version, "files": files})
    write_json(root.with_suffix(".validation.json"),
               {"manifest_sha256": file_sha(manifest), "splits": splits, **extra})


@pytest.fixture
def package(tmp_path):
    root = tmp_path / "reports"
    root.mkdir()
    for split in ("validation", "test"):
        name = f"{split}.png"
        (root / name).write_bytes(split.encode())
        record = {"sample_id": split, "patient_id": "person-" + split, "images": [name],
                  "split": split, "instruction": "Describe the test image.", "findings": "Blue square.",
                  "impression": "Shape.", "report": "Findings: Blue square.\nImpression: Shape."}
        (root / f"{split}.jsonl").write_text(jsonl([record]))
    return root


COUNTS = {"validation": 1, "test": 1}


def test_sparse_receipt_is_compatible_when_only_missing_empty_partitions(package):
    seal(package, COUNTS)
    assert verify_report_release(package)["patients"] == 2


@pytest.mark.parametrize("splits", [{}, {"validation": 1}, {"validation": True, "test": 1},
                                    {"validation": 1.0, "test": 1}, {**COUNTS, "../alternate": 0}])
def test_receipt_cannot_skip_a_partition_or_redirect_verification(package, splits):
    seal(package, splits)
    with pytest.raises(ValueError, match="split|test|partition"):
        verify_report_release(package)


@pytest.mark.parametrize("field,value", [
    ("patient_id", "  "), ("sample_id", "\t"), ("images", ["test.png", "test.png"]),
    ("images", []), ("findings", None), ("images", ["manifest.json"]),
])
def test_incomplete_record_fails_cleanly(package, field, value):
    path = package / "test.jsonl"
    path.write_text(jsonl([read_json(path) | {field: value}]))
    seal(package, COUNTS)
    with pytest.raises(ValueError):
        verify_report_release(package)


def test_repackaged_image_crosses_split_even_under_different_patient_names(package):
    (package / "test.png").write_bytes((package / "validation.png").read_bytes())
    seal(package, COUNTS)
    with pytest.raises(ValueError, match="image.*crosses"):
        verify_report_release(package)


def test_summary_and_patient_counts_are_verified(package):
    write_json(package / "summary.json", {"splits": COUNTS})
    seal(package, COUNTS, patients=1)
    with pytest.raises(ValueError, match="patient"):
        verify_report_release(package)
    write_json(package / "summary.json", {"splits": {"validation": 2, "test": 0}})
    seal(package, COUNTS)
    with pytest.raises(ValueError, match="split"):
        verify_report_release(package)


@pytest.mark.parametrize("version", ["hme-xr-rrg-holdout-v1", "graz-wrist-rrg-holdout-v1",
                                     "spine-mets-rrg-holdout-v1"])
def test_evaluation_partition_cannot_be_reassigned_to_train(package, version):
    entry = read_json(package / "test.jsonl") | {"split": "train"}
    (package / "test.jsonl").rename(package / "train.jsonl")
    (package / "train.jsonl").write_text(jsonl([entry]))
    seal(package, {"train": 1, "validation": 1, "test": 0}, version=version)
    with pytest.raises(ValueError, match="evaluation"):
        verify_report_release(package)


@pytest.mark.parametrize("mutation", ["adapter", "accepted"])
def test_resealed_exports_must_match_actual_partition_rows(package, mutation):
    records = [read_json(package / f"{s}.jsonl") for s in ("validation", "test")]
    (package / "accepted.jsonl").write_text(jsonl(records))
    for framework in ("trl", "llamafactory"):
        (package / framework).mkdir()
        (package / framework / "train.jsonl").write_text("")
        for record in records:
            (package / framework / f"{record['split']}.jsonl").write_text(
                jsonl([export_visual_report(record, framework)]))
    seal(package, COUNTS)
    assert verify_report_release(package)["records"] == 2
    if mutation == "adapter":
        (package / "trl/train.jsonl").write_text(jsonl([export_visual_report(records[0], "trl")]))
    else:
        (package / "accepted.jsonl").write_text(jsonl([records[0], records[0]]))
    seal(package, COUNTS)
    with pytest.raises(ValueError, match="adapter|accepted"):
        verify_report_release(package)


@pytest.mark.parametrize("name", ["receipt", "manifest", "dangling"])
def test_release_rejects_untracked_and_external_links(package, name):
    seal(package, COUNTS)
    if name == "dangling":
        (package / "extra").symlink_to("missing")
    else:
        path = package.with_suffix(".validation.json") if name == "receipt" else package / "manifest.json"
        target = path.rename(package.parent / "outside")
        path.symlink_to(target)
    with pytest.raises(ValueError, match="symlink|receipt"):
        verify_report_release(package)


def spine_receipt(root):
    summary = {"splits": COUNTS, "status": "partial", "patients": 2}
    write_json(root / "validation.json", summary)
    for split in COUNTS:
        path = root / f"{split}.jsonl"
        name = f"{split}.nii.gz"
        (root / f"{split}.png").rename(root / name)
        path.write_text(jsonl([read_json(path) | {"images": [name]}]))
    seal(root, version="spine-mets-rrg-holdout-v1", **summary)
    path = root / "manifest.json"
    manifest = read_json(path)
    manifest["files"] = {name: {"sha256": sha, "bytes": (root / name).stat().st_size}
                         for name, sha in manifest["files"].items()}
    write_json(path, manifest | {"validation": summary})
    write_json(root.with_suffix(".validation.json"), summary | {"manifest_sha256": file_sha(path)})


@pytest.mark.parametrize("change", ["summary", "count", "training", "size", "text_as_image"])
def test_descriptor_pins_and_registration_share_evaluation_boundaries(package, change):
    from finetune_data_lab.rrg import register_release

    spine_receipt(package)
    assert verify_report_release(package)["patients"] == 2
    manifest = package / "manifest.json"
    receipt = package.with_suffix(".validation.json")
    data = read_json(manifest)
    if change == "summary":
        write_json(package / "validation.json", {"splits": COUNTS})
    elif change == "count":
        write_json(receipt, read_json(receipt) | {"patients": 3})
    elif change == "training":
        write_json(receipt, read_json(receipt) | {"splits": {"train": 2}})
    else:
        if change == "size":
            data["files"]["test.nii.gz"]["bytes"] += 1
        else:
            path = package / "test.jsonl"
            path.write_text(jsonl([read_json(path) | {"images": ["validation.json"]}]))
            data["files"]["test.jsonl"] = {"bytes": path.stat().st_size, "sha256": file_sha(path)}
        write_json(manifest, data)
        write_json(receipt, read_json(receipt) | {"manifest_sha256": file_sha(manifest)})
    with pytest.raises(ValueError, match="summary|evaluation|size|image type"):
        verify_report_release(package)
    if change in ("summary", "count", "training"):
        catalog = package.parent / "catalog.json"
        write_json(catalog, {"assets": []})
        with pytest.raises(ValueError, match="summary|evaluation"):
            register_release(package.parent, package, asset_id="synthetic", purpose="evaluation_only",
                             license_name="fixture")
        assert read_json(catalog) == {"assets": []}


def test_resealed_research_text_must_match_report_sections(tmp_path):
    package = tmp_path / "reports"
    package.mkdir()
    (package / "one.nii.gz").write_bytes(b"synthetic byte identity only")
    record = {"sample_id": "one", "patient_id": "fixture:one", "split": "train", "images": ["one.nii.gz"],
              "findings": "Blue.", "impression": "Shape.", "report": "Findings: Red.\nImpression: Shape."}
    (package / "train.jsonl").write_text(jsonl([record]))
    write_json(package / "summary.json", {"splits": {"train": 1}})
    seal(package, {"train": 1}, version="bone-rrg-ct-training-research-v1")
    with pytest.raises(ValueError, match="report differs"):
        verify_report_release(package)


@pytest.mark.parametrize("case", ["known_holdout", "benchmark_path", "receipt_scope", "failed", "staged",
                                 "training_rows", "patient_count"])
def test_catalog_rejects_contradictory_purpose_or_unreleased_receipt(package, case):
    from finetune_data_lab.rrg import register_release

    root = package.parent
    purpose = "train_only"
    if case == "known_holdout":
        spine_receipt(package)
        assert verify_report_release(package)["patients"] == 2
    else:
        if case == "benchmark_path":
            (root / "benchmarks").mkdir()
            package = package.rename(root / "benchmarks" / package.name)
        extra = {"scope": "evaluation_only"} if case == "receipt_scope" else {}
        status = case if case in ("failed", "staged") else "partial"
        if case == "training_rows":
            purpose = "synthetic_evaluation_only"
            row = read_json(package / "test.jsonl") | {"split": "train"}
            (package / "test.jsonl").rename(package / "train.jsonl")
            (package / "train.jsonl").write_text(jsonl([row]))
        if case == "patient_count":
            extra["patients"] = True
        seal(package, {"train": 1, "validation": 1} if case == "training_rows" else COUNTS, status=status, **extra)
    write_json(root / "catalog.json", {"assets": []})
    with pytest.raises(ValueError, match="evaluation|register|patient"):
        register_release(root, package, asset_id="synthetic", purpose=purpose, license_name="fixture")
    assert read_json(root / "catalog.json") == {"assets": []}


def test_holdout_can_be_registered_as_partial_evaluation_only(package):
    from finetune_data_lab.rrg import register_release

    spine_receipt(package)
    write_json(package.parent / "catalog.json", {"assets": []})
    record = register_release(package.parent, package, asset_id="synthetic",
                              purpose="spine_evaluation_only", license_name="fixture")
    assert record["status"] == "partial" and record["source_patient_groups"] == 2
    assert record["splits"] == COUNTS


def test_registration_preserves_declared_license_and_access_scope(package):
    from finetune_data_lab.rrg import register_release

    seal(package, COUNTS, status="partial")
    manifest = package / "manifest.json"
    write_json(manifest, read_json(manifest) | {"license": "CC BY NC ND 4.0"})
    receipt = package.with_suffix(".validation.json")
    write_json(receipt, read_json(receipt) | {"manifest_sha256": file_sha(manifest)})
    catalog = package.parent / "catalog.json"
    write_json(catalog, {"assets": []})
    opts = {"asset_id": "synthetic", "purpose": "evaluation_only"}
    with pytest.raises(ValueError, match="license"):
        register_release(package.parent, package, **opts, license_name="CC-BY-4.0")
    assert read_json(catalog) == {"assets": []}
    record = register_release(package.parent, package, **opts, license_name="cc-by-nc-nd-4.0")
    assert record["access_policy"] == "local_noncommercial_immutable_published_version"
