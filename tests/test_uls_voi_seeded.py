"""Synthetic geometry and authenticated-parent boundary tests; no live inference."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from finetune_data_lab import uls_voi_seeded as seeded
from finetune_data_lab import uls_voi_batch_framework as framework
from test_uls_voi_batch import make as make_parent, repin, rows, write

batch, trial, q = seeded.batch, seeded.trial, seeded.q


def volumes():
    # Nonuniform axes and k distinguish transposition and the center/max-area plane.
    ct = (np.arange(256, dtype=np.float32)[:, None, None] * 2
          + np.arange(256, dtype=np.float32)[None, :, None] * 4
          + np.arange(128, dtype=np.float32)[None, None, :] * 3)
    mask = np.zeros(seeded.SHAPE, dtype=np.uint8)
    mask[120:135, 126:133, 64] = 1
    mask[141:144, 145:148, 64] = 1  # All components, not just the seed-connected 2D one.
    mask[100:160, 110:170, 63] = 1  # Maximum area is a different plane.
    header = {"affine_RAS_native": np.eye(4).tolist(), "xyzt_units_raw": 0,
              "spacing_native": [1., 1., 1.]}
    return ct, mask, header


def pin_quality(args, parent, monkeypatch):
    monkeypatch.setattr(q, "SOURCE_MANIFEST", batch._hash(args[0] / "manifest.json"))
    monkeypatch.setattr(q, "PACKAGE_MANIFEST", batch._hash(parent / "manifest.json"))


@pytest.fixture
def fixed(tmp_path, monkeypatch):
    # Small real receipt fixtures exercise the existing complete parent verifier.
    # Only the NEW volume decoder is replaced with explicitly synthetic large-grid
    # arrays; no result here claims acceptance of real ULS23 data.
    args = make_parent(tmp_path, monkeypatch, partial=(7,))
    write(args[0] / "manifest.json", {"synthetic": "source-checkpoint"})
    parent = tmp_path / "parent"
    assert batch.build_batch(*args, parent)["accepted"] == 9
    pin_quality(args, parent, monkeypatch)
    ct, mask, header = volumes()
    seen = []

    def read_pair(source, pair):
        seen.append(pair["source_lesion_id"])
        return ct, mask, header

    monkeypatch.setattr(seeded, "_read_pair", read_pair)
    return (*args, parent), ct, mask, header, seen


def test_center_plane_all_components_display_and_point_are_not_box_corners():
    ct, mask, _ = volumes()
    png, mpng, ref = seeded._plane(ct, mask)
    assert int(np.argmax(mask.sum(axis=(0, 1)))) == 63
    assert ref["source_k_index"] == 64 and ref["segmented_pixels"] == 114
    assert ref["pixel_bbox"] == [120, 126, 144, 148]
    assert ref["normalized_bbox"] == [468, 492, 563, 579]
    assert ref["seed"]["normalized_xy"] == [502, 502]
    assert ref["seed"]["pixel_center_xy"] == [128.5, 128.5]
    assert ref["seed"]["normalized_roundtrip_pixel_xy"] == [128, 128]
    assert ref["seed"]["normalized_xy"] != ref["normalized_bbox"][:2]
    import io
    with Image.open(io.BytesIO(mpng)) as image:
        actual_mask = np.asarray(image)
        assert np.array_equal(actual_mask, mask[:, :, 64].T)
        assert actual_mask[146, 142] == actual_mask[128, 128] == 1
    expected = np.floor(np.clip((ct[:, :, 64].T + 500.) / 2000., 0, 1) * 255. + .5).astype(np.uint8)
    with Image.open(io.BytesIO(png)) as image:
        assert image.mode == "L" and np.array_equal(np.asarray(image), expected)
        assert int(np.asarray(image)[99, 111]) == 167
    assert ref["display_receipt"]["point_overlay"] is False
    assert ref["display_receipt"]["mask_overlay"] is False
    assert ref["display_receipt"]["clinical_HU_calibration_verified"] is False


def test_outer_edges_reach1000_and_do_not_clip_reference():
    ct, _, _ = volumes()
    mask = np.zeros(seeded.SHAPE, dtype=np.uint8)
    mask[128, 128, 64] = mask[255, 255, 64] = 1
    ref = seeded._plane(ct, mask)[2]
    assert ref["pixel_bbox"] == [128, 128, 256, 256]
    assert ref["normalized_bbox"] == [500, 500, 1000, 1000]
    assert ref["segmented_pixels"] == 2


def test_all_256_pixel_centers_roundtrip_in_both_axes():
    for i in range(256):
        value, recovered = seeded._point_xy([i, 255 - i], [256, 256])
        assert value == [int(np.floor((i + .5) / 256 * 1000 + .5)),
                         int(np.floor((255 - i + .5) / 256 * 1000 + .5))]
        assert recovered == [i, 255 - i]
    assert seeded._point_xy([128, 128], [256, 256]) == ([502, 502], [128, 128])


@pytest.mark.parametrize("point,size", [([-1, 128], [256, 256]), ([256, 128], [256, 256]),
    ([True, 128], [256, 256]), ([128.0, 128], [256, 256]), ([1, 128], [2000, 256]),
    ([128], [256]), ([128, 128], [0, 256])])
def test_out_of_bounds_or_unrepresentable_points_are_not_repaired(point, size):
    with pytest.raises(seeded.SeededError):
        seeded._point_xy(point, size)


@pytest.mark.parametrize("bad", ["background", "nonbinary", "shape", "outside", "moved_seed"])
def test_fixed_seed_and_native_center_cannot_be_replaced(monkeypatch, bad):
    ct, mask, _ = volumes()
    if bad == "background": mask[128, 128, 64] = 0
    if bad == "nonbinary":
        mask = mask.astype(np.float32); mask[128, 128, 64] = .5
    if bad == "shape": ct, mask = ct[:, :, :64], mask[:, :, :64]
    if bad == "outside": monkeypatch.setattr(seeded, "SEED", (256, 128, 64))
    if bad == "moved_seed": monkeypatch.setattr(seeded, "SEED", (127, 128, 64))
    with pytest.raises(seeded.SeededError):
        seeded._plane(ct, mask)


def test_complete_parent_verified_candidates_and_readonly_replay(fixed, tmp_path):
    args, _, _, _, seen = fixed
    before_source, before_parent = trial._snapshot(args[0]), trial._snapshot(args[4])
    out = tmp_path / "seeded"
    report = seeded.build_seeded(*args, out)
    assert (report["accepted"], report["rejected"], report["decisions"], report["status"]) == (9, 1, 10, "partial")
    assert report["qualified_training_rows"] == report["new_source_groups"] == 0
    assert report["conditioning_required"] and report["same_source_groups_as_parent"]
    assert report["new_PNG_benchmark_gate_executed"]
    assert not report["paired_single_variable_model_comparison"]
    assert not report["arbitrary_point_generalization_verified"]
    assert len(set(seen)) == 9 and "bone_00107_lesion_01" not in seen
    accepted = rows(out / "accepted.jsonl")
    assert [r["id"] for r in accepted] == [f"sample-{i:03d}" for i in (1, 2, 3, 4, 5, 6, 7, 9, 10)]
    assert len(rows(out / "decisions.jsonl")) == 10
    assert rows(out / "rejected.jsonl")[0]["reasons"] == rows(args[4] / "rejected.jsonl")[0]["reasons"]
    for row in accepted:
        assert row["qa"]["question"] == seeded.QUESTION
        assert row["qa"]["answer"] == "[468,492,563,579]"
        assert row["reference"]["source_k_index"] == 64
        assert row["reference"]["seed"]["source_mask_foreground_verified"]
        assert row["reference"]["geometry"]["spacing_mm"] is None
        assert row["training_eligible"] is row["production_eligible"] is False
    result = seeded.verify_seeded(*args, out)
    assert result["status"] == "passed" and result["accepted"] == 9
    assert result["source_unchanged"] and result["parent_package_unchanged"]
    assert trial._snapshot(args[0]) == before_source and trial._snapshot(args[4]) == before_parent
    assert not list(out.rglob("train.jsonl")) and not list(out.rglob("eval.jsonl"))


def test_pure_framework_helpers_accept_seeded_adapters_without_fixed_old_worker(fixed, tmp_path):
    args, *_ = fixed; out = tmp_path / "seeded"
    seeded.build_seeded(*args, out)
    cases, adapters = framework._candidate_rows(out, seeded.QUESTION)
    assert len(cases) == len(adapters["trl"]) == len(adapters["llamafactory"]) == 9
    scratch = tmp_path / "temporary-loader-view"
    assert len(framework._view(out, scratch, question=seeded.QUESTION)) == 9
    for adapter in (out / "trl/candidates.jsonl", out / "llamafactory/candidates.jsonl"):
        text = adapter.read_text()
        assert "[502,502]" in text
        assert not any(private in text for private in ("bone_", "reference_masks", "source_k_index", "pixel_bbox", "source_mask"))


def test_background_seed_is_quarantined_without_fallback_to_maximum_area(fixed, monkeypatch, tmp_path):
    args, ct, mask, header, _ = fixed
    bad = mask.copy(); bad[128, 128, 64] = 0
    assert bad[:, :, 63].sum() > bad[:, :, 64].sum()
    monkeypatch.setattr(seeded, "_read_pair", lambda root, pair:
        (ct, bad if pair["source_lesion_id"] == "bone_00100_lesion_01" else mask, header))
    out = tmp_path / "seeded"; report = seeded.build_seeded(*args, out)
    assert (report["accepted"], report["rejected"]) == (8, 2)
    first = rows(out / "decisions.jsonl")[0]
    assert first["status"] == "quarantined" and any("not foreground" in reason for reason in first["reasons"])
    assert "sample-001" not in {row["id"] for row in rows(out / "accepted.jsonl")}
    assert seeded.verify_seeded(*args, out)["accepted"] == 8


def test_new_center_PNGs_really_run_v8_exclusion_and_whole_connected_groups(fixed, monkeypatch, tmp_path):
    args, ct, mask, _, _ = fixed
    image = tmp_path / "center.png"; image.write_bytes(seeded._plane(ct, mask)[0])
    info = batch.quality.inspect_image(image)
    write(args[3], {"purpose": "evaluation_only", "images": [{"sha256": info["sha256"], "pixel_sha256": info["pixel_sha256"]}]})
    monkeypatch.setattr(batch, "INPUT_PINS", batch.INPUT_PINS | {"benchmark": batch._hash(args[3])})
    new_parent = tmp_path / "new-parent"
    assert batch.build_batch(*args[:4], new_parent)["accepted"] == 9  # Different old images remain eligible.
    pin_quality(args, new_parent, monkeypatch)
    seen = []; real = batch.quality.exclude_benchmark_groups

    def inspect(records, manifest):
        sizes = []
        for record in records:
            with Image.open(record.images[0].path) as im:
                sizes.append(im.size)
        seen.append(sizes)
        return real(records, manifest)

    monkeypatch.setattr(batch.quality, "exclude_benchmark_groups", inspect)
    out = tmp_path / "seeded"
    report = seeded.build_seeded(*args[:4], new_parent, out)
    assert [len(c) for c in seen] == [9, 9]
    assert seen[0] == [(5, 7)] * 9 and seen[1] == [(256, 256)] * 9
    assert report["accepted"] == 0 and report["rejected"] == 10
    assert report["rejection_reasons"]["seeded_center_PNG_benchmark_connected_group"] == 9


@pytest.mark.parametrize("blocked", ["official_test", "development_all_suffixes"])
def test_parent_prefix_gates_are_required_not_overridden(tmp_path, monkeypatch, blocked):
    ids = [f"bone_{i + 100:05d}_lesion_01" for i in range(10)]
    ids[0] = "bone_90000_lesion_99" if blocked == "official_test" else "bone_00002_lesion_99"
    args = make_parent(tmp_path, monkeypatch, partial=(7,), ids=ids)
    write(args[0] / "manifest.json", {"synthetic": "source-checkpoint"})
    parent = tmp_path / "parent"
    assert batch.build_batch(*args, parent)["accepted"] == 8
    pin_quality(args, parent, monkeypatch)
    monkeypatch.setattr(seeded, "_read_pair", lambda *a: pytest.fail("Seed decoding cannot override parent gate"))
    with pytest.raises(ValueError, match="every fixed accepted row"):
        seeded.build_seeded(*args, parent, tmp_path / "out")


@pytest.mark.parametrize("mutation", ["point", "native_seed", "layer", "bbox", "image_overlay", "adapter_leak", "mask"])
def test_repinning_does_not_legalize_wrong_point_frame_pixels_or_private_prompt(fixed, tmp_path, mutation):
    args, *_ = fixed; out = tmp_path / "seeded"; seeded.build_seeded(*args, out)
    if mutation in {"point", "native_seed", "layer", "bbox"}:
        accepted = rows(out / "accepted.jsonl"); ref = accepted[0]["reference"]
        if mutation == "point": ref["seed"]["normalized_xy"] = [503, 502]
        if mutation == "native_seed": ref["seed"]["native_voxel_index"] = [127, 128, 64]
        if mutation == "layer": ref["source_k_index"] = 63
        if mutation == "bbox": ref["pixel_bbox"][2] -= 1
        (out / "accepted.jsonl").write_bytes(trial._lines(accepted))
    elif mutation == "adapter_leak":
        adapted = rows(out / "trl/candidates.jsonl")
        adapted[0]["prompt"][0]["content"].append({"type": "text", "text": "PRIVATE source mask and reference bbox"})
        (out / "trl/candidates.jsonl").write_bytes(trial._lines(adapted))
    else:
        path = out / ("images/sample-001.png" if mutation == "image_overlay" else "reference_masks/sample-001.png")
        with Image.open(path) as im: pixels = np.array(im)
        pixels[128, 128] = 255 if mutation == "image_overlay" else 0
        path.write_bytes(trial._png(pixels))
    repin(out)
    with pytest.raises(seeded.SeededError, match="manifest|replay"):
        seeded.verify_seeded(*args, out)


@pytest.mark.parametrize("mode", ["existing", "source_child", "parent_child", "parent_ancestor", "alias", "development"])
def test_alias_overwrite_and_input_overlap_fail_before_derivation(fixed, tmp_path, mode):
    args, *_ = fixed; out = tmp_path / "out"
    if mode == "existing": out.mkdir()
    if mode == "source_child": out = args[0] / "out"
    if mode == "parent_child": out = args[4] / "out"
    if mode == "parent_ancestor": out = tmp_path
    if mode == "alias": out.symlink_to(args[4], target_is_directory=True)
    if mode == "development": out = batch.DEVELOPMENT_ROOT / "out"
    with pytest.raises((ValueError, FileExistsError)):
        seeded.build_seeded(*args, out)


@pytest.mark.parametrize("target", ["source", "parent", "metadata"])
def test_input_drift_cannot_be_hidden_by_child_manifest(fixed, tmp_path, target):
    args, *_ = fixed; out = tmp_path / "seeded"; seeded.build_seeded(*args, out)
    path = {"source": args[0] / "manifest.json", "parent": args[4] / "accepted.jsonl", "metadata": args[1]}[target]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        seeded.verify_seeded(*args, out)


def test_extra_file_is_not_accepted_even_after_manifest_repin(fixed, tmp_path):
    args, *_ = fixed; out = tmp_path / "seeded"; seeded.build_seeded(*args, out)
    (out / "untracked-private-answer.txt").write_text("SYNTHETIC PRIVATE ANSWER")
    repin(out)
    with pytest.raises(seeded.SeededError, match="manifest"):
        seeded.verify_seeded(*args, out)


def test_contract_pins_parent_execution_closure_and_its_own_bytes():
    identity = seeded.contract()
    assert set(identity["implementation_sha256"]) == set(q.IMPLEMENTATIONS) | {"uls_voi_seeded.py"}
    assert identity["parent_verification_contract"] == q.contract()
    assert identity["normalized_seed_xy"] == [502, 502]
    assert identity["point_authorship"] == "not an original author-supplied exact click field"
    assert not identity["training_eligible"] and identity["model_calls"] == 0
