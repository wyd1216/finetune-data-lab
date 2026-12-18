"""Synthetic full-range display boundaries; no downloaded inputs or inference."""
import inspect
import io
from copy import deepcopy

import numpy as np
import pytest
import test_uls_voi_seeded as seeded_fixtures
from PIL import Image
from test_uls_voi_batch import repin, rows

from finetune_data_lab import uls_voi_tail_display as tail

frozen_seeded = seeded_fixtures.fixed
seeded, q, trial, batch = tail.seeded, tail.q, tail.trial, tail.batch


@pytest.fixture
def fixed(frozen_seeded, tmp_path, monkeypatch):
    args, ct, mask, header, seen = frozen_seeded
    control = tmp_path / "seeded-control"
    assert seeded.build_seeded(*args, control)["accepted"] == 9
    monkeypatch.setattr(tail, "SEEDED_MANIFEST", batch._hash(control / "manifest.json"))
    return (*args, control), ct, mask, header, seen


def test_full_volume_not_center_plane_selects_extrema_and_center_need_not_reach_endpoints():
    ct = np.full(seeded.SHAPE, 50., dtype=np.float32)
    ct[2, 3, 0] = -100.
    ct[4, 5, 127] = 500.
    png, display = tail._render(ct)
    assert display["window"]["lower"] == -100.
    assert display["window"]["upper"] == 500.
    assert display["window"]["population_count"] == ct.size
    assert display["full_volume"]["png_zero_count"] == display["full_volume"]["png_255_count"] == 1
    assert display["center_plane"]["png_zero_count"] == display["center_plane"]["png_255_count"] == 0
    with Image.open(io.BytesIO(png)) as image:
        assert image.mode == "L" and image.size == (256, 256)
        assert np.array_equal(np.asarray(image), np.full((256, 256), 64, dtype=np.uint8))


def test_endpoints_saturation_and_interior_rounding_are_not_strict_clipping():
    values = np.array([0., .1, 1., 254., 254.9, 255.])
    window = tail._full_range_window(values)
    result = tail._statistics(values, window)
    assert result["strict_below_count"] == result["strict_above_count"] == result["strict_clipping_count"] == 0
    assert result["equal_lower_count"] == result["equal_upper_count"] == 1
    assert result["png_zero_count"] == result["png_255_count"] == 2
    assert result["interior_rounding_zero_count"] == result["interior_rounding_255_count"] == 1
    assert result["quantization_step"] == 1.
    assert result["maximum_absolute_reconstruction_error"] == pytest.approx(.1)
    assert result["half_step_bound_verified"] and not result["lossless"]


def test_dense_roundtrip_error_bound_and_coarser_resolution_are_reported():
    values = np.linspace(-1000., 4000., 100001)
    result = tail._statistics(values, tail._full_range_window(values))
    assert result["quantization_step"] == 5000 / 255
    assert result["coarser_than_old_fixed_step"]
    assert result["maximum_absolute_reconstruction_error"] <= result["half_step_bound"] + 1e-10
    assert result["distinct_display_codes"] == 256
    assert result["count"] > result["distinct_display_codes"] and not result["lossless"]


def test_inside_but_distinct_native_values_can_share_a_code_without_clipping():
    values = np.array([0., .1, .2, 1000.])
    result = tail._statistics(values, tail._full_range_window(values))
    assert result["distinct_display_codes"] == 2
    assert result["strict_clipping_count"] == 0
    assert result["mean_absolute_reconstruction_error"] > 0


@pytest.mark.parametrize("values", [[], [np.nan], [0., np.inf], [0., -np.inf], [1., 1.], [0., 0.]])
def test_invalid_or_constant_interval_is_rejected_without_fallback(values):
    with pytest.raises(tail.TailDisplayError, match="finite|degenerate"):
        tail._full_range_window(values)


def test_finite_extrema_with_nonfinite_span_are_rejected():
    with pytest.raises(tail.TailDisplayError, match="nonfinite"):
        tail._full_range_window([-np.finfo(np.float64).max, np.finfo(np.float64).max])


def test_nonfinite_off_plane_voxel_is_not_ignored():
    ct = np.arange(np.prod(seeded.SHAPE), dtype=np.float32).reshape(seeded.SHAPE)
    ct[0, 0, 0] = np.nan
    assert np.isfinite(ct[:, :, 64]).all()
    with pytest.raises(tail.TailDisplayError, match="finite"):
        tail._render(ct)


def test_parameter_api_has_no_mask_model_or_percentile_input():
    assert list(inspect.signature(tail._full_range_window).parameters) == ["ct"]
    assert list(inspect.signature(tail._render).parameters) == ["ct"]
    window = tail._full_range_window([0., 0., 10., 5000.])
    assert (window["lower"], window["upper"]) == (0., 5000.)
    assert window["zeros_included"]
    assert not any(window[name] for name in ("mask_used_to_select_parameters", "model_used_to_select_parameters", "percentiles_used", "offset_correction_applied"))


@pytest.mark.parametrize("values", [[-1., 0.], [255., 256.], [np.nan], [np.inf]])
def test_outside_or_nonfinite_statistics_cannot_silently_clip(values):
    with pytest.raises(tail.TailDisplayError, match="finite|outside"):
        tail._statistics(values, tail._full_range_window([0., 255.]))


def test_frozen_window_span_cannot_be_replaced_with_unbound_values():
    window = tail._full_range_window([0., 255.])
    window["span"] = 254.
    with pytest.raises(tail.TailDisplayError, match="interval"):
        tail._pixels([0., 255.], window)


def test_contract_keeps_task_and_unknown_units_and_old_dependency_identity():
    identity = tail.contract()
    assert tail.QUESTION == seeded.QUESTION
    assert identity["seeded_verification_contract"] == seeded.contract()
    assert set(identity["implementation_sha256"]) == set(seeded.IMPLEMENTATIONS) | {"uls_voi_tail_display.py"}
    assert "cli.py" not in identity["implementation_sha256"]
    assert identity["source_k_index"] == 64 and identity["normalized_seed_xy"] == [502, 502]
    assert identity["qualified_training_rows"] == identity["new_reference_samples"] == identity["new_source_groups"] == 0
    assert not identity["training_eligible"] and not identity["clinical_HU_calibration_verified"]
    assert "zero is not known padding" in identity["display"]["range"]


def test_exact_package_replay_same_task_same_mask_new_display_and_no_qualification(fixed, tmp_path):
    args, ct, mask, _, _ = fixed
    before = {str(path): tail._tree(path) for path in (args[0], args[4], args[5])}
    output = tmp_path / "tail"
    result = tail.build_tail_display(*args, output)
    assert (result["accepted"], result["rejected"], result["decisions"], result["status"]) == (9, 1, 10, "partial")
    assert result["new_PNG_benchmark_gate_executed"] and result["single_variable_display_alternative"]
    assert result["qualified_training_rows"] == result["new_source_groups"] == result["new_reference_samples"] == 0
    assert not result["training_eligible"] and not result["paired_model_improvement_measured"]
    originals, actual = rows(args[5] / "accepted.jsonl"), rows(output / "accepted.jsonl")
    assert [row["id"] for row in actual] == [row["id"] for row in originals]
    for old, new in zip(originals, actual, strict=True):
        assert new["qa"] == old["qa"]
        assert new["images"] == old["images"]
        assert new["image_sha256"] != old["image_sha256"]
        assert new["reference"]["seed"] == old["reference"]["seed"]
        assert new["reference"]["normalized_bbox"] == old["reference"]["normalized_bbox"]
        assert new["reference"]["geometry"] == old["reference"]["geometry"]
        assert new["reference"]["mask_sha256"] == old["reference"]["mask_sha256"]
        assert new["reference"]["seeded_control_display_receipt"] == old["reference"]["display_receipt"]
        assert new["display_lineage"]["image_sha256"] == old["image_sha256"]
        assert new["display_lineage"]["seeded_package_manifest_sha256"] == tail.SEEDED_MANIFEST
        display = new["reference"]["display_receipt"]
        assert display["window"]["lower"] == float(ct.min())
        assert display["window"]["upper"] == float(ct.max())
        assert display["center_plane"]["count"] == 256 * 256
        assert display["target_mask_statistics_after_parameters_frozen"]["count"] == int(mask[:, :, 64].sum())
        assert not display["target_statistics_used_for_parameter_selection"]
        assert not new["training_eligible"] and not new["production_eligible"]
        assert new["development_only"]
    quarantined = rows(output / "rejected.jsonl")
    assert len(quarantined) == 1 and quarantined[0]["id"] == "sample-008"
    assert quarantined[0]["reasons"] == rows(args[5] / "rejected.jsonl")[0]["reasons"]
    assert not (output / "images/sample-008.png").exists()
    assert not list(output.rglob("train.jsonl"))
    for adapter in ("trl/candidates.jsonl", "llamafactory/candidates.jsonl"):
        text = (output / adapter).read_text()
        assert len(rows(output / adapter)) == 9
        assert not any(private in text for private in ("bone_", "reference_mask", "source_k_index", "display_control", "lower", "upper"))
    assert tail.verify_tail_display(*args, output)["status"] == "passed"
    assert all(tail._tree(path) == before[str(path)] for path in (args[0], args[4], args[5]))


@pytest.mark.parametrize("mutation", ["new_png", "old_control_hash", "point", "answer", "source", "layer", "adapter_leak", "extra"])
def test_repinning_cannot_legalize_changed_pixels_lineage_task_or_file_set(fixed, tmp_path, mutation, monkeypatch):
    args, ct, *_ = fixed
    output = tmp_path / "tail"
    # All nine fixture decodes return the same array. Render it once per
    # derivation, with fresh metadata for each row. The full replay test above
    # exercises the unchanged production path for every image.
    ct.setflags(write=False)
    render = tail._render
    cached = None

    def render_fixture(volume):
        nonlocal cached
        assert volume is ct and not volume.flags.writeable
        if cached is None:
            cached = render(volume)
        return deepcopy(cached)

    monkeypatch.setattr(tail, "_render", render_fixture)
    tail.build_tail_display(*args, output)
    cached = None  # The independent verifier must derive its own expected pixels.
    if mutation == "new_png":
        path = output / "images/sample-001.png"
        with Image.open(path) as image:
            pixels = np.array(image)
        pixels[1, 2] ^= 1; path.write_bytes(trial._png(pixels))
    elif mutation == "adapter_leak":
        adapted = rows(output / "trl/candidates.jsonl")
        adapted[0]["prompt"][0]["content"].append({"type": "text", "text": "reference_mask and bbox"})
        (output / "trl/candidates.jsonl").write_bytes(trial._lines(adapted))
    elif mutation == "extra":
        (output / "extra.txt").write_text("synthetic extra")
    else:
        accepted = rows(output / "accepted.jsonl"); row = accepted[0]
        if mutation == "old_control_hash": row["display_lineage"]["image_sha256"] = "0" * 64
        if mutation == "point": row["reference"]["seed"]["normalized_xy"] = [503, 502]
        if mutation == "answer": row["qa"]["answer"] = "[0,0,1000,1000]"
        if mutation == "source": row["reference"]["source_ct_sha256"] = "0" * 64
        if mutation == "layer": row["reference"]["source_k_index"] = 63
        (output / "accepted.jsonl").write_bytes(trial._lines(accepted))
    repin(output)
    with pytest.raises(tail.TailDisplayError, match="manifest|inventory|replay"):
        tail.verify_tail_display(*args, output)


@pytest.mark.parametrize("mode", ["existing", "source_child", "parent_child", "control_child", "control_parent", "alias", "development"])
def test_overlap_alias_and_overwrite_fail_before_source_derivation(fixed, tmp_path, monkeypatch, mode):
    args, *_ = fixed; output = tmp_path / "out"
    if mode == "existing": output.mkdir()
    if mode == "source_child": output = args[0] / "out"
    if mode == "parent_child": output = args[4] / "out"
    if mode == "control_child": output = args[5] / "out"
    if mode == "control_parent": output = tmp_path
    if mode == "alias": output.symlink_to(args[5], target_is_directory=True)
    if mode == "development": output = batch.DEVELOPMENT_ROOT / "out"
    monkeypatch.setattr(tail, "_derive", lambda *a: pytest.fail("Forbidden output reached derivation"))
    with pytest.raises((ValueError, FileExistsError)):
        tail.build_tail_display(*args, output)


def test_fixed_control_digest_blocks_another_package_before_any_inference(fixed, tmp_path, monkeypatch):
    args, *_ = fixed
    monkeypatch.setattr(tail, "SEEDED_MANIFEST", "0" * 64)
    with pytest.raises(tail.TailDisplayError, match="control manifest"):
        tail.build_tail_display(*args, tmp_path / "out")


def test_control_task_change_still_fails_when_its_manifest_is_rehashed(fixed, tmp_path, monkeypatch):
    args, *_ = fixed
    changed = rows(args[5] / "accepted.jsonl")
    changed[0]["qa"]["question"] = "Synthetic unprompted localization changes the task"
    (args[5] / "accepted.jsonl").write_bytes(trial._lines(changed)); repin(args[5])
    monkeypatch.setattr(tail, "SEEDED_MANIFEST", batch._hash(args[5] / "manifest.json"))
    with pytest.raises(ValueError, match="manifest|replay"):
        tail.build_tail_display(*args, tmp_path / "out")


def test_real_new_PNG_benchmark_gate_can_quarantine_whole_source_groups(fixed, tmp_path, monkeypatch):
    args, *_ = fixed
    real = batch.quality.exclude_benchmark_groups
    calls = []
    def reject_alternative(records, manifest):
        calls.append([record.images[0].sha256 for record in records])
        # Parent and seeded verifier calls still run the existing real gate.
        if len(calls) == 4:
            assert len(records) == 9
            return [], [{"id": row.id, "reason": "synthetic evaluated identity"} for row in records]
        return real(records, manifest)
    monkeypatch.setattr(batch.quality, "exclude_benchmark_groups", reject_alternative)
    report = tail.build_tail_display(*args, tmp_path / "out")
    assert len(calls) == 4
    assert report["accepted"] == 0 and report["rejected"] == 10
    assert report["rejection_reasons"]["full_range_PNG_benchmark_connected_group"] == 9
    assert not list((tmp_path / "out/images").glob("*.png"))


def test_changed_input_during_render_is_detected_without_publishing(fixed, tmp_path, monkeypatch):
    args, *_ = fixed
    real = tail._render; mutated = False
    def mutate(ct):
        nonlocal mutated
        result = real(ct)
        if not mutated:
            mutated = True
            with (args[5] / "source-license.txt").open("ab") as stream:
                stream.write(b"synthetic drift")
        return result
    monkeypatch.setattr(tail, "_render", mutate)
    with pytest.raises(tail.TailDisplayError, match="changed during"):
        tail.build_tail_display(*args, tmp_path / "out")
    assert not (tmp_path / "out").exists()
