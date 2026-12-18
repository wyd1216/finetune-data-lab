"""Synthetic cross-package tests. No patient names or text should reach the aggregate."""
import json

import numpy as np
import pytest
import test_quality_export as fixtures
from PIL import Image

from finetune_data_lab.cli import main
from finetune_data_lab.export import export_dataset
from finetune_data_lab.package_audit import audit_overlap
from finetune_data_lab.rrg import export_visual_report, file_sha, jsonl
from finetune_data_lab.storage import write_json

record_factory = fixtures.record_factory


def qa_package(root, *records):
    samples = [fixtures.sample(r, identifier=f"sample-{i}", answer="Round." if i != 1 else "Circular.")
               for i, r in enumerate(records)]
    export_dataset(samples, list(records), root, {"target_count": max(1, len(records)), "status": "partial"})
    return root


def test_cli_reports_lossless_reencoding_without_disclosing_examples(record_factory, tmp_path, capsys):
    original = record_factory("one", split="train")
    changed = fixtures._encoded_copy(original.images[0], tmp_path / "other.png")
    copy = record_factory("two", split="test", patient="private-example", images=[changed])
    one = qa_package(tmp_path / "primary", original)
    two = qa_package(tmp_path / "evaluation", copy)
    args = ["audit-overlap", str(one), "--compare", str(two)]
    assert main(args) == 0
    fast = json.loads(capsys.readouterr().out)
    assert fast["comparisons"][0]["shared"] == {"image_bytes": 0, "pixels": None, "patient_groups": None}
    assert main([*args, "--pixels"]) == 2
    output = capsys.readouterr().out
    result = json.loads(output)
    assert result["comparisons"][0]["shared"] == {"image_bytes": 0, "pixels": 1, "patient_groups": None}
    assert result["cross_split_pairs_with_overlap"] == 1
    assert not any(value in output for value in [
        str(tmp_path), "private-example", original.images[0].sha256, "Round.", "visible bright mark"])


def test_overlapping_versions_and_prompt_concentration_are_not_independent_samples(record_factory, tmp_path):
    items = [record_factory(str(i), split="train") for i in range(3)]
    main_package = qa_package(tmp_path / "main", *items)
    subset = qa_package(tmp_path / "subset", items[0])
    report = audit_overlap(main_package, subset)
    counts = report["packages"][0]["splits"]["train"]
    assert counts["known_patient_groups"] is None
    assert counts["repeated_prompt_rows"] == 3 and counts["mode_rows_among_repeated_prompts"] == 2
    assert counts["most_frequent_target_rows"] == 2 and counts["distinct_targets"] == 2
    assert report["packages"][1]["splits"]["train"]["repeated_prompt_rows"] == 0
    assert report["comparisons"][0]["shared"]["image_bytes"] == 1
    assert report["cross_split_pairs_with_overlap"] == 0


@pytest.mark.parametrize("source,overlap", [("synthetic", 1), ("unrelated", None)])
def test_matching_patient_numbers_require_a_common_namespace(record_factory, tmp_path, source, overlap):
    left = qa_package(tmp_path / "left", record_factory("a", split="train", patient="same"))
    right = qa_package(tmp_path / "right", record_factory("b", split="test", patient="same", source=source))
    report = audit_overlap(left, right)
    assert report["comparisons"][0]["shared"]["patient_groups"] == overlap
    assert report["cross_split_pairs_with_overlap"] == int(bool(overlap))


def test_empty_and_corrupt_packages_are_not_presented_as_successful_comparisons(record_factory, tmp_path):
    empty = qa_package(tmp_path / "empty")
    assert audit_overlap(empty)["packages"][0]["splits"] == {}
    package = qa_package(tmp_path / "package", record_factory("a", split="train"))
    next((package / "images").iterdir()).write_bytes(b"tamper")
    with pytest.raises(ValueError, match="checksum"):
        audit_overlap(empty, package)


def xr_package(root, value, patient=None):
    root.mkdir()
    image = root / "gray.png"
    Image.fromarray(np.full((16, 12), value, dtype=np.uint16)).save(image)
    counts = {"train": 0, "validation": 1, "test": 0}
    (root / "validation.jsonl").write_text(jsonl([{
        "split": "validation", "patient_id": patient or f"synthetic:{value}", "sample_id": "exam",
        "images": [image.name], "findings": "test finding", "impression": "test impression"}]))
    summary = {"scope": "evaluation_only", "splits": counts}
    write_json(root / "summary.json", summary)
    write_json(root / "manifest.json", {"version": "bone-xr-public-development-v1",
                                       "files": {p.name: file_sha(p) for p in root.iterdir()}})
    write_json(root.with_suffix(".validation.json"), summary | {"manifest_sha256": file_sha(root / "manifest.json")})
    return root


def test_uint16_grayscale_comparison_does_not_collapse_distinct_native_values(tmp_path):
    left, right = xr_package(tmp_path / "a", 512), xr_package(tmp_path / "b", 513)
    report = audit_overlap(left, right, pixels=True)
    assert audit_overlap(left, right, pixels=True, workers=2) == report
    assert report["comparisons"][0]["shared"] == {"pixels": 0, "image_bytes": 0, "patient_groups": 0}
    assert report["packages"][0]["splits"]["validation"]["rows_with_prompt"] == 0


def test_overlapping_hme_patient_is_visible_across_different_release_names(tmp_path):
    patient = "Mendeley-HME:fixture"
    left = xr_package(tmp_path / "development", 1, patient)
    right = tmp_path / "holdout"
    right.mkdir()
    Image.new("L", (10, 10), 200).save(right / "example.png")
    record = {"sample_id": "exam", "patient_id": patient, "images": ["example.png"], "split": "test",
              "findings": "A", "impression": "B", "instruction": "Report",
              "report": "Findings: A\n\nImpression: B"}
    for name in ("test", "accepted"):
        (right / f"{name}.jsonl").write_text(jsonl([record]))
    for framework in ("trl", "llamafactory"):
        (right / framework).mkdir()
        for name in ("test", "train", "validation"):
            payload = jsonl([export_visual_report(record, framework)]) if name == "test" else ""
            (right / framework / f"{name}.jsonl").write_text(payload)
    summary = {"splits": {"test": 1}}
    write_json(right / "summary.json", summary)
    files = {p.relative_to(right).as_posix(): file_sha(p) for p in right.rglob("*") if p.is_file()}
    write_json(right / "manifest.json", {"version": "hme-xr-rrg-holdout-v1", "files": files})
    write_json(right.with_suffix(".validation.json"), summary | {"manifest_sha256": file_sha(right / "manifest.json")})
    result = audit_overlap(left, right, pixels=True)
    assert result["comparisons"][0]["shared"] == {"image_bytes": 0, "pixels": 0, "patient_groups": 1}
    assert result["cross_split_pairs_with_overlap"] == 1
    assert patient not in json.dumps(result)
    unrelated = xr_package(tmp_path / "other", 2, "DHA:fixture")
    assert audit_overlap(unrelated, right)["comparisons"][0]["shared"]["patient_groups"] is None


def test_audit_failure_does_not_print_private_paths_or_row_data(record_factory, tmp_path, capsys):
    valid = qa_package(tmp_path / "valid", record_factory("b", split="train"))
    package = qa_package(tmp_path / "private-directory", record_factory("a", split="train"))
    source = package / "sources.jsonl"
    row = json.loads(source.read_text())
    source.write_text(json.dumps(row | {"images": "private-record"}) + "\n")
    fixtures._rehash(package, source.name)
    capsys.readouterr()  # Discard fixture setup. Verify one valid package before the invalid one.
    assert main(["audit-overlap", str(valid), "--compare", str(package)]) == 1
    output = capsys.readouterr()
    assert not output.out and json.loads(output.err)["status"] == "failed"
    assert "private" not in output.err and str(tmp_path) not in output.err
    assert main(["audit-overlap", str(package), "--workers", "2"]) == 1
    assert "--pixels" in capsys.readouterr().err
