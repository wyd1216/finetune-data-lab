"""Synthetic XR v2 pairing and supervision regressions."""

from copy import deepcopy
from pathlib import Path

import pytest

from finetune_data_lab import btxrd_instances as xr
from finetune_data_lab.localization_geometry import GeometryRejection


def test_requires_unique_perfect_matching():
    assert xr.unique_matching({0: [2, 3], 1: [2]}) == {0: 3, 1: 2}
    with pytest.raises(GeometryRejection, match="ambiguous_pairing"):
        xr.unique_matching({0: [2, 3], 1: [2, 3]})
    with pytest.raises(GeometryRejection, match="no_complete"):
        xr.unique_matching({0: [2], 1: [2]})


def test_reordered_pairing_and_supervision():
    def shape(kind, points):
        return {"shape_type": kind, "points": points, "label": "private_class"}

    identity = {"image_format": "JPEG", "image_path": "test.jpeg"}
    annotation = {"imagePath": "test.jpeg", "imageWidth": 100, "imageHeight": 100, "shapes": [
        shape("polygon", [[79, 80], [90, 80], [82, 90]]),
        shape("rectangle", [[0, 0], [20, 20]]),
        shape("polygon", [[1, 1], [10, 1], [7, 18]]),
        shape("rectangle", [[75, 75], [92, 94]])]}
    original = deepcopy(annotation)
    regions = xr.instances(annotation, 100, 100, ["private_class"], identity)
    assert original == annotation
    assert [r["polygon_index"] for r in regions] == [2, 0]
    assert [r["cell"] for r in regions] == [["upper", "image-left"], ["lower", "image-right"]]
    findings, impression = xr.report(regions)
    assert "[750,750,920,940]" in findings and "[0,0,200,200]" in findings
    assert "private_class" not in findings + impression
    assert "No target bone tumor" in xr.report([])[0]
    annotation["shapes"].pop()
    with pytest.raises(GeometryRejection, match="unmatched_shape_counts"):
        xr.instances(annotation, 100, 100, ["private_class"], identity)


def test_shared_receipt_must_pin_full_package(tmp_path, monkeypatch):
    from finetune_data_lab.rrg import file_sha, verify_report_release
    from finetune_data_lab.storage import write_json

    root = tmp_path / "releases" / "btxrd-xr-rrg-v2"
    counts = {"train": 5, "validation": 0, "test": 0}
    write_json(root / "manifest.json", {"schema_version": root.name, "counts": counts})
    result = {"status": "passed", "manifest_sha256": file_sha(root / "manifest.json"),
              "counts": counts}
    monkeypatch.setattr(xr, "verify", lambda _: pytest.fail("Bad receipts must fail before source replay"))
    with pytest.raises(ValueError, match="Missing XR"):
        verify_report_release(root)
    receipt = root.with_suffix(".validation.json")
    write_json(receipt, {"manifest_sha256": "b" * 64, "splits": result["counts"]})
    with pytest.raises(ValueError, match="pin or counts"):
        verify_report_release(root)
    write_json(receipt, {"manifest_sha256": result["manifest_sha256"], "splits": {**counts, "train": 4}})
    with pytest.raises(ValueError, match="pin or counts"):
        verify_report_release(root)
    monkeypatch.setattr(xr, "verify", lambda _: result)
    write_json(receipt, {"manifest_sha256": result["manifest_sha256"], "splits": result["counts"]})
    assert verify_report_release(root) == result
    (root / "untracked").symlink_to("missing")
    with pytest.raises(ValueError, match="symlink"):
        verify_report_release(root)


def test_template_quotas_are_deterministic_and_without_replacement(monkeypatch):
    import random

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from prepare_btxrd_template_view import balanced_controls

    rows = [{"report": "A" if i < 90 else "B", "id": i} for i in range(100)]
    sample = balanced_controls(rows, 16, random.Random(42))
    assert sample == balanced_controls(rows, 16, random.Random(42))
    assert sum(row["report"] == "B" for row in sample) == 4
    assert len({r["id"] for r in sample}) == 16


def test_template_view_uses_only_post_calibration_pool(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from prepare_btxrd_template_view import select

    rows = [{"source_id": str(i), "image_sha256": str(i), "report": "control"} for i in range(513)]
    eligible = {str(i): {"regions": [{}] * (0 if i < 256 else 1 if i < 448 else 2)} for i in range(512)}
    sample, controls, selected_controls = select(rows, eligible)
    assert len(controls) == len(selected_controls) == 256
    assert {r["source_id"] for r in sample} == set(eligible)


def test_registration_requires_source_replay_before_publishing(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import register_btxrd_xr_v2 as register

    monkeypatch.setattr(register, "RUN", tmp_path)
    releases = tmp_path / "releases"
    releases.mkdir()
    monkeypatch.setattr(register, "RELEASES", releases)
    checks = dict.fromkeys(["prompt_mask_verified", "image_mask_verified", "padding_mask_verified",
                            "answer_boundary_verified", "no_truncation", "all_selected_rows_covered"], True)
    real = dict(checks, samples=3188, images=3188, whole_image_pixel_checks=3188)
    frameworks = {key: {"status": "passed", "framework": key, "training_started": False, "real_export": real}
                  for key in ("trl", "llamafactory")}
    register.write_json(tmp_path / "framework/report.json", {
        "status": "passed", "package_manifest_sha256": register.PIN, "frameworks": frameworks})
    (tmp_path / "package").mkdir()
    monkeypatch.setattr(register, "verify_report_release", lambda _: {"manifest_sha256": register.PIN,
                                                                      "counts": {"train": 3188}})
    monkeypatch.setattr(register, "build", lambda folder: register.write_json(folder / "manifest.json", {}))
    with pytest.raises(ValueError, match="Source replay"):
        register.main()
    assert not list(releases.iterdir()) and (tmp_path / "package").is_dir()


@pytest.mark.parametrize("train", [True, 1.0])
def test_xr_manifest_counts_are_typed_before_replay_or_registration(tmp_path, monkeypatch, train):
    from finetune_data_lab.rrg import file_sha, register_release, verify_report_release
    from finetune_data_lab.storage import read_json, write_json

    root = tmp_path / "releases" / "btxrd-xr-rrg-v2"
    counts = {"train": 1, "validation": 0, "test": 0}
    write_json(root / "manifest.json", {"schema_version": root.name, "files": {}, "counts": {**counts, "train": train}})
    pin = file_sha(root / "manifest.json")
    write_json(root.with_suffix(".validation.json"), {"manifest_sha256": pin, "status": "partial", "splits": counts})
    monkeypatch.setattr(xr, "verify", lambda _: pytest.fail("Bad counts must fail before source replay"))
    with pytest.raises(ValueError, match="counts"):
        verify_report_release(root)
    write_json(tmp_path / "catalog.json", {"assets": []})
    with pytest.raises(ValueError, match="counts"):
        register_release(tmp_path, root, asset_id="synthetic", purpose="train_only", license_name="fixture")
    assert read_json(tmp_path / "catalog.json") == {"assets": []}
