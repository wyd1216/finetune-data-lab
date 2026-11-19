"""Explicit tiny synthetic NIfTI sources; never substitute them in production."""
import gzip
import hashlib
import io
import json
import struct

import numpy as np
from PIL import Image
import pytest

from finetune_data_lab import uls_voi_trial as trial


def nifti(array, *, endian="<", units=0, slope=1., intercept=0., origin=(0., 0., 0.),
          s_origin=None, dim0=4, datatype=16, qcode=1, scode=1):
    array = np.asarray(array)
    types = {16: ("f4", 32), 4: ("i2", 16), 2: ("u1", 8)}
    dtype, bits = types[datatype]
    header = bytearray(352)
    pack = lambda fmt, off, *values: struct.pack_into(endian + fmt, header, off, *values)
    pack("i", 0, 348); pack("8h", 40, dim0, *array.shape, 1, 1, 1, 1)
    pack("2h", 70, datatype, bits); pack("8f", 76, 1., .75, 1.25, 2., 1., 1., 1., 1.)
    pack("3f", 108, 352., slope, intercept); header[123] = units
    pack("2h", 252, qcode, scode); pack("3f", 268, *origin)
    sx, sy, sz = s_origin if s_origin is not None else origin
    pack("12f", 280, .75, 0., 0., sx, 0., 1.25, 0., sy, 0., 0., 2., sz)
    header[344:348] = b"n+1\0"
    return gzip.compress(bytes(header) + array.astype(endian + dtype).tobytes(order="F"), mtime=0)


def mutate_header(blob, offset, fmt, *values):
    b = bytearray(gzip.decompress(blob)); struct.pack_into("<" + fmt, b, offset, *values)
    return gzip.compress(bytes(b), mtime=0)


def source(tmp_path, monkeypatch, *, ct=None, mask=None, ct_kw=None, mask_kw=None,
           ct_blob=None, mask_blob=None):
    path = tmp_path / "source"; path.mkdir()
    ct = np.arange(5*7*4, dtype=np.float32).reshape(5, 7, 4) * 20 - 700 if ct is None else ct
    if mask is None:
        mask = np.zeros((5, 7, 4), dtype=np.float32)
        mask[1:3, 2:5, 1] = 1; mask[1:3, 2:5, 2] = 1
    (path / "ct-original.nii.gz").write_bytes(ct_blob if ct_blob is not None else nifti(ct, **(ct_kw or {})))
    (path / "label-original.nii.gz").write_bytes(mask_blob if mask_blob is not None else nifti(mask, **(mask_kw or {})))
    (path / "synthetic-evidence.txt").write_text("SYNTHETIC TEST ONLY: no patient or medical truth")
    manifest = {"version": "uls-bone-voi-original-probe-1", "purpose": "evaluation_development_only",
        "source_record": 10035161, "source_version": "1.0.1", "source_lesion_id": "bone_00002_lesion_01",
        "training_eligible": False, "production_eligible": False, "native_voxel_pairing_passed": True,
        "metric_geometry_verified": False, "reliable_patient_count": None, "original_exam_count": None,
        "files": trial._inventory(trial._snapshot(path))}
    (path / "manifest.json").write_bytes(trial._encoded(manifest))
    monkeypatch.setattr(trial, "SOURCE_PINS", {name: trial._sha((path / name).read_bytes())
        for name in ("manifest.json", "ct-original.nii.gz", "label-original.nii.gz")})
    return path, ct, mask


def row(path):
    return json.loads((path / "accepted.jsonl").read_text())


def repin(path):
    manifest = json.loads((path / "manifest.json").read_text())
    files = trial._inventory(trial._snapshot(path)); files.pop("manifest.json")
    manifest["files"] = files; manifest["fullset_sha256"] = trial._sha(trial._encoded(files))
    (path / "manifest.json").write_bytes(trial._encoded(manifest))


def test_non_square_axis_order_tie_bbox_exports_and_immutable_replay(tmp_path, monkeypatch):
    raw, ct, mask = source(tmp_path, monkeypatch)
    before = trial._snapshot(raw); out = tmp_path / "trial"
    result = trial.build_trial(raw, out)
    assert result["accepted"] == 1 and result["selected_k_index"] == 1
    assert trial.verify_trial(raw, out)["status"] == "passed"
    assert trial._snapshot(raw) == before
    item = row(out)
    assert item["reference"]["pixel_bbox"] == [1, 2, 3, 5]
    assert item["reference"]["normalized_bbox"] == [200, 285, 600, 715]
    assert item["qa"] == {"question": trial.QUESTION, "answer": "[200,285,600,715]"}
    assert item["split"] == trial.SPLIT and item["training_eligible"] is False
    assert item["images"] == ["images/sample-000.png"]
    assert "bone_00002" not in item["images"][0] and "lesion" not in item["images"][0]
    with Image.open(out / item["images"][0]) as image:
        assert image.mode == "L" and image.size == (5, 7)
        expected = np.floor(np.clip((ct[:, :, 1].T.astype(float) + 500) / 2000, 0, 1) * 255 + .5).astype(np.uint8)
        assert np.array_equal(np.asarray(image), expected)
    with Image.open(out / item["reference"]["reference_mask"]) as image:
        assert np.array_equal(np.asarray(image), mask[:, :, 1].T.astype(np.uint8))
    assert result["source_ct_header"]["spatial_units_code"] == 0
    assert result["source_ct_header"]["spacing_mm"] is None
    assert result["metric_geometry_verified"] is False
    assert result["source_ct_header"]["dim"][0] == 4
    for name in ("trl/eval.jsonl", "llamafactory/eval.jsonl"):
        text = (out / name).read_text()
        assert "reference_mask" not in text and "bone_00002" not in text and "SYNTHETIC" not in text
    assert not list(out.rglob("train.jsonl"))
    assert not list(out.rglob("dataset_info.json"))


def test_big_endian_three_dimensional_source_is_recomputed(tmp_path, monkeypatch):
    raw, _, _ = source(tmp_path, monkeypatch, ct_kw={"endian": ">", "dim0": 3}, mask_kw={"endian": ">", "dim0": 3})
    out = tmp_path / "trial"; trial.build_trial(raw, out)
    assert trial.verify_trial(raw, out)["status"] == "passed"
    assert json.loads((out / "trial.json").read_text())["source_ct_header"]["endianness"] == "big"


def test_scaling_applied_before_display_and_binary_check(tmp_path, monkeypatch):
    mask = np.zeros((5, 7, 4), dtype=np.float32); mask[1:3, 2:5, 0] = 2
    raw, ct, _ = source(tmp_path, monkeypatch, mask=mask, ct_kw={"slope": 2., "intercept": -500.}, mask_kw={"slope": .5})
    out = tmp_path / "trial"; trial.build_trial(raw, out)
    with Image.open(out / row(out)["images"][0]) as image:
        expected = np.floor(np.clip(ct[:, :, 0].T.astype(float) * 2 / 2000, 0, 1) * 255 + .5).astype(np.uint8)
        assert np.array_equal(np.asarray(image), expected)
    assert row(out)["reference"]["segmented_pixels"] == 6


def test_zero_slope_ignores_nonfinite_inactive_intercept_without_nan_json(tmp_path, monkeypatch):
    raw, _, _ = source(tmp_path, monkeypatch, ct_kw={"slope": 0., "intercept": float("nan")})
    out = tmp_path / "trial"; trial.build_trial(raw, out)
    report = json.loads((out / "trial.json").read_text())
    assert report["source_ct_header"]["effective_intercept"] == 0
    assert report["source_ct_header"]["scl_inter_raw"] == "nan"
    assert trial.verify_trial(raw, out)["status"] == "passed"


def test_all_disconnected_foreground_is_preserved_in_total_bbox(tmp_path, monkeypatch):
    mask = np.zeros((5, 7, 4), dtype=np.float32); mask[0, 0, 2] = mask[4, 6, 2] = 1
    raw, _, _ = source(tmp_path, monkeypatch, mask=mask)
    out = tmp_path / "trial"; trial.build_trial(raw, out)
    assert row(out)["reference"]["pixel_bbox"] == [0, 0, 5, 7]
    assert row(out)["reference"]["normalized_bbox"] == [0, 0, 1000, 1000]
    assert row(out)["reference"]["segmented_pixels"] == 2


def test_single_bottom_right_pixel_uses_outer_edge_1000(tmp_path, monkeypatch):
    mask = np.zeros((5, 7, 4), dtype=np.float32); mask[4, 6, 3] = 1
    raw, _, _ = source(tmp_path, monkeypatch, mask=mask)
    out = tmp_path / "trial"; trial.build_trial(raw, out)
    assert row(out)["reference"]["pixel_bbox"] == [4, 6, 5, 7]
    assert row(out)["reference"]["normalized_bbox"] == [800, 857, 1000, 1000]


def test_selected_clipping_is_reported_without_changing_window_or_plane(tmp_path, monkeypatch):
    ct = np.full((5, 7, 4), 50., dtype=np.float32); ct[1:3, 2:5, 1] = -9000.
    raw, _, _ = source(tmp_path, monkeypatch, ct=ct)
    out = tmp_path / "trial"; trial.build_trial(raw, out)
    display = row(out)["reference"]["display_receipt"]
    assert row(out)["reference"]["source_k_index"] == 1
    assert display["target_fraction_below_interval"] == 1.
    assert display["target_fraction_inside_interval"] == 0.
    assert display["source_numeric_interval"] == [-500, 1500]
    assert display["clinical_HU_calibration_verified"] is False


@pytest.mark.parametrize("case", ["empty", "nonbinary", "nanmask", "nanct", "shape", "pairaffine", "forms", "nocode", "scale", "units", "truncated", "payload", "magic", "extension", "dtype", "qfac", "nonfiniteform", "vox_offset", "nonsingleton"])
def test_malformed_or_mismatched_originals_fail_without_output(tmp_path, monkeypatch, case):
    ct = np.zeros((5, 7, 4), dtype=np.float32)
    mask = np.zeros_like(ct); mask[1, 2, 1] = 1
    ck = {}; mk = {}; cb = mb = None
    if case == "empty": mask[:] = 0
    elif case == "nonbinary": mask[1, 2, 1] = .5
    elif case == "nanmask": mask[1, 2, 1] = np.nan
    elif case == "nanct": ct[0, 0, 0] = np.nan
    elif case == "shape": mask = np.ones((5, 7, 5), dtype=np.float32)
    elif case == "pairaffine": mk["origin"] = (1, 0, 0)
    elif case == "forms": mk["s_origin"] = (1, 0, 0)
    elif case == "nocode": ck["qcode"] = 0
    elif case == "scale": ck["slope"] = float("nan")
    elif case == "units": mk["units"] = 2
    elif case == "truncated": cb = nifti(ct)[:-4]
    elif case == "payload": cb = gzip.compress(gzip.decompress(nifti(ct))[:-4], mtime=0)
    elif case == "magic": cb = mutate_header(nifti(ct), 344, "4s", b"ni1\0")
    elif case == "extension": cb = mutate_header(nifti(ct), 348, "4B", 1, 0, 0, 0)
    elif case == "dtype": cb = mutate_header(nifti(ct), 70, "2h", 128, 24)
    elif case == "qfac": cb = mutate_header(nifti(ct), 76, "f", -1.)
    elif case == "nonfiniteform": cb = mutate_header(nifti(ct), 280, "f", float("nan"))
    elif case == "vox_offset": cb = mutate_header(nifti(ct), 108, "f", 352.5)
    elif case == "nonsingleton": cb = mutate_header(nifti(ct), 48, "h", 2)
    raw, _, _ = source(tmp_path, monkeypatch, ct=ct, mask=mask, ct_kw=ck, mask_kw=mk, ct_blob=cb, mask_blob=mb)
    before = trial._snapshot(raw); out = tmp_path / "trial"
    with pytest.raises(trial.TrialError): trial.build_trial(raw, out)
    assert not out.exists() and trial._snapshot(raw) == before


@pytest.mark.parametrize("bound,value", [("MAX_BYTES", 500), ("MAX_VOXELS", 100)])
def test_decoded_and_voxel_bounds_are_enforced(tmp_path, monkeypatch, bound, value):
    raw, _, _ = source(tmp_path, monkeypatch)
    monkeypatch.setattr(trial, bound, value)
    with pytest.raises(trial.TrialError, match="bound"): trial.build_trial(raw, tmp_path / "trial")


@pytest.mark.parametrize("name", ["ct-original.nii.gz", "manifest.json", "synthetic-evidence.txt"])
def test_source_pins_or_full_inventory_cannot_be_rewritten(tmp_path, monkeypatch, name):
    raw, _, _ = source(tmp_path, monkeypatch)
    p = raw / name; p.write_bytes(p.read_bytes() + b"changed")
    with pytest.raises(trial.TrialError): trial.build_trial(raw, tmp_path / "trial")


@pytest.mark.parametrize("name", ["images/sample-000.png", "reference_masks/sample-000.png", "accepted.jsonl", "trl/eval.jsonl", "llamafactory/eval.jsonl", "trial.json", "contract.json"])
def test_tampering_is_rejected_even_after_repinning_manifest(tmp_path, monkeypatch, name):
    raw, _, _ = source(tmp_path, monkeypatch); out = tmp_path / "trial"; trial.build_trial(raw, out)
    p = out / name
    if name.endswith(".png"):
        with Image.open(p) as image: pixels = np.array(image)
        pixels[0, 0] = (int(pixels[0, 0]) + 1) % 256
        p.write_bytes(trial._png(pixels))
    else:
        value = json.loads(p.read_text())
        if name == "accepted.jsonl": value["qa"]["answer"] = "[0,0,1000,1000]"
        elif name == "trl/eval.jsonl": value["completion"][0]["content"][0]["text"] = "[0,0,1000,1000]"
        elif name == "llamafactory/eval.jsonl": value["images"] = ["reference_masks/sample-000.png"]
        else: value["altered"] = True
        p.write_bytes(trial._encoded(value))
    repin(out)
    with pytest.raises(trial.TrialError, match="replay"): trial.verify_trial(raw, out)


def test_formal_train_file_extra_manifest_and_source_changes_fail(tmp_path, monkeypatch):
    raw, _, _ = source(tmp_path, monkeypatch); out = tmp_path / "trial"; trial.build_trial(raw, out)
    (out / "train.jsonl").write_text("{}\n"); repin(out)
    with pytest.raises(trial.TrialError, match="coverage"): trial.verify_trial(raw, out)


@pytest.mark.parametrize("mode", ["existing", "inside_source", "ancestor_source", "output_symlink", "parent_symlink", "source_symlink", "source_file_symlink"])
def test_write_alias_overlap_and_overwrite_paths_are_forbidden(tmp_path, monkeypatch, mode):
    raw, _, _ = source(tmp_path, monkeypatch); out = tmp_path / "trial"
    if mode == "existing": out.mkdir()
    elif mode == "inside_source": out = raw / "child"
    elif mode == "ancestor_source": out = tmp_path
    elif mode == "output_symlink": out.symlink_to(raw, target_is_directory=True)
    elif mode == "parent_symlink":
        link = tmp_path / "parent-link"; link.symlink_to(tmp_path, target_is_directory=True); out = link / "trial"
    elif mode == "source_symlink":
        link = tmp_path / "source-link"; link.symlink_to(raw, target_is_directory=True); raw = link
    elif mode == "source_file_symlink":
        p = raw / "synthetic-evidence.txt"; p.unlink(); p.symlink_to(raw / "manifest.json")
    with pytest.raises(trial.TrialError): trial.build_trial(raw, out)


def test_no_public_production_source_bypass_parameter(tmp_path, monkeypatch):
    raw, _, _ = source(tmp_path, monkeypatch)
    with pytest.raises(TypeError): trial.build_trial(raw, tmp_path / "trial", synthetic_fixture=True)


def test_atomic_publication_does_not_overwrite_a_racing_output(tmp_path, monkeypatch):
    raw, _, _ = source(tmp_path, monkeypatch); out = tmp_path / "trial"
    real = trial._publish
    def race(stage, destination):
        destination.mkdir(); (destination / "sentinel").write_text("keep")
        real(stage, destination)
    monkeypatch.setattr(trial, "_publish", race)
    with pytest.raises(FileExistsError): trial.build_trial(raw, out)
    assert (out / "sentinel").read_text() == "keep"
    assert not list(tmp_path.glob(".uls-voi-trial-*"))
