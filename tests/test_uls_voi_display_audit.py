"""Numeric information-loss boundaries and authenticated offline audit replay."""
import gzip
import json
from pathlib import Path
import socket
import struct
import subprocess

import numpy as np
import pytest

from finetune_data_lab import uls_voi_display_audit as audit
from test_uls_voi_batch import repin, rows
from test_uls_voi_seeded import fixed as seeded_fixed

seeded, trial = audit.seeded, audit.trial


def test_strict_outside_endpoint_and_interior_rounding_are_distinct_partitions():
    values = np.array([-501., -500., -499., -496., 1496., 1499., 1500., 1501.])
    facts = audit._display_stats(values)
    assert facts["strict_below_count"] == facts["strict_above_count"] == 1
    assert facts["equal_lower_count"] == facts["equal_upper_count"] == 1
    assert facts["interior_rounding_zero_count"] == facts["interior_rounding_255_count"] == 1
    assert facts["png_zero_count"] == facts["png_255_count"] == 3
    assert facts["inside_count"] == 6
    assert facts["outside_clipping_error"] == {"count": 2, "maximum_absolute_error": 1., "mean_absolute_error": 1.}
    assert facts["in_range_quantization"]["maximum_absolute_error"] <= 2000 / 255 / 2


def test_quantization_can_lose_information_without_any_strict_clipping():
    values = np.array([-500., -499., 0., .1, .2, 1499., 1500.])
    facts = audit._display_stats(values)
    assert facts["strict_below_count"] == facts["strict_above_count"] == 0
    assert facts["outside_clipping_error"]["count"] == 0
    assert facts["outside_clipping_error"]["maximum_absolute_error"] is None
    assert facts["in_range_quantization"]["mean_absolute_error"] > 0
    assert facts["in_range_quantization"]["step"] == 2000 / 255
    assert facts["distinct_display_codes"] < len(values)


def test_all_outside_has_no_fictitious_in_range_roundtrip_error():
    facts = audit._display_stats([-900., 1700.])
    assert facts["in_range_quantization"]["count"] == 0
    assert facts["in_range_quantization"]["maximum_absolute_error"] is None
    assert facts["outside_clipping_error"] == {"count": 2, "maximum_absolute_error": 400., "mean_absolute_error": 300.}


@pytest.mark.parametrize("values", [[], [np.nan], [np.inf], [1., -np.inf]])
def test_display_statistics_refuse_empty_or_nonfinite_values(values):
    with pytest.raises(audit.DisplayAuditError):
        audit._display_stats(values)


def test_mask_free_linear_percentiles_include_zeros_and_entire_volume():
    volume = np.array([0., 0., 0., 10., 20.]).reshape(1, 1, 5)
    window = audit._percentile_window(volume)
    assert window["lower"] == 0
    assert window["upper"] == pytest.approx(19.8)
    assert window["finite_count"] == window["population_count"] == 5
    assert window["method"] == "linear" and window["zeros_included"]
    # Picking target voxels or a two-dimensional plane would give other bounds.
    assert window != audit._percentile_window(volume[:, :, 3:])
    assert not window["mask_used_to_select_parameters"] and not window["model_used_to_select_parameters"]


def test_counterfactual_filters_only_nonfinite_voxels_and_has_no_target_argument():
    import inspect
    assert list(inspect.signature(audit._percentile_window).parameters) == ["ct"]
    window = audit._percentile_window([0., 10., np.nan, np.inf])
    assert window["finite_count"] == window["nonfinite_count"] == 2
    assert window["lower"] == pytest.approx(.05)
    assert window["upper"] == pytest.approx(9.95)
    with pytest.raises(audit.DisplayAuditError, match="No finite"):
        audit._percentile_window([np.nan, np.inf])


def test_constant_counterfactual_is_undefined_without_fallback_or_false_zero_loss():
    window = audit._percentile_window(np.zeros((2, 3, 4)))
    assert window["status"] == "undefined_degenerate_interval"
    assert window["lower"] == window["upper"] == 0
    proxy = audit._clip_proxy([0., 10.], window)
    assert proxy["strict_above_fraction"] is None and proxy["theoretical_quantization_step"] is None
    assert proxy["inside_fraction"] is None


def test_counterfactual_proxy_is_numeric_not_a_generated_alternative_image():
    window = {"status": "defined", "lower": -1., "upper": 1.}
    proxy = audit._clip_proxy([-2., -1., 0., 1., 2.], window)
    assert proxy["strict_below_count"] == proxy["strict_above_count"] == 1
    assert proxy["inside_fraction"] == .6
    assert proxy["theoretical_quantization_step"] == 2 / 255
    assert not any("png" in name or "pixel" in name for name in proxy)


@pytest.mark.parametrize("endianness", ["little", "big"])
@pytest.mark.parametrize("bounds", [(0., 0.), (-10., 10.), (float("nan"), 10.)])
def test_calibration_header_hint_has_no_display_or_HU_authority(tmp_path, endianness, bounds):
    raw = bytearray(136)
    struct.pack_into(("<" if endianness == "little" else ">") + "2f", raw, 124, bounds[1], bounds[0])
    path = tmp_path / "header.nii.gz"; path.write_bytes(gzip.compress(raw))
    hint = audit._cal_hint(path, {"endianness": endianness})
    assert hint["used_to_select_display"] is hint["HU_calibration_proof"] is False
    assert hint["nonzero_ordered_interval"] == (bounds == (-10., 10.))
    assert hint["cal_min_raw"] is None if not np.isfinite(bounds[0]) else hint["cal_min_raw"] == bounds[0]


@pytest.fixture
def fixed(seeded_fixed, tmp_path, monkeypatch):
    # Real tiny source/receipt/official-split/parent authentication is retained.
    # As in the seed recipe tests, only this recipe's volume decoder is replaced
    # by explicit synthetic 256x256x128 arrays; this is not live source acceptance.
    args, ct, mask, header, _ = seeded_fixed
    package = tmp_path / "seeded"
    seeded.build_seeded(*args, package)
    real_header = trial._load_nifti(next(args[0].glob("pairs/*/ct-original.nii.gz")))[1]
    synthetic_header = real_header | header | {"shape_ijk": list(seeded.SHAPE)}
    monkeypatch.setattr(audit, "_read_ct", lambda *_: (ct, synthetic_header))
    monkeypatch.setattr(audit, "_read_mask", lambda *_: (mask, synthetic_header))
    return (*args, package), ct, mask


def _guard_paths(args):
    return {str(path): audit._tree(path) for path in (args[0], args[4], args[5], audit.batch.DEVELOPMENT_ROOT)}


def test_real_parent_and_seed_authentication_then_all_ten_offline_observations(fixed, tmp_path, monkeypatch):
    args, ct, mask = fixed
    before = _guard_paths(args)
    attempts = []
    def blocked(*a, **k):
        attempts.append("forbidden")
        raise AssertionError("Offline display audit attempted network/model/subprocess")
    monkeypatch.setattr(socket, "socket", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(subprocess, "Popen", blocked)
    monkeypatch.setattr(audit.q.CodexRunner, "__init__", blocked)
    monkeypatch.setattr(audit.q.DetectionCodexRunner, "__init__", blocked)
    monkeypatch.setattr(audit.q.InstrumentedRunner, "__init__", blocked)
    out = tmp_path / "audit"
    report = audit.audit_display(*args, out)
    assert report["source_decision_count"] == 10 and report["candidate_reference_count"] == 9
    assert report["numeric_plane_observations"] == 50 and report["mask_plane_observations"] == 45
    assert report["model_calls"] == report["network_requests"] == report["new_images_written"] == report["new_QA_rows"] == 0
    assert not report["training_eligible"] and not report["display_preference_selected"]
    assert report["reliable_patient_count"] is report["clinical_exam_count"] is None
    assert set(p.name for p in out.iterdir()) == {"audit.json", "contract.json", "manifest.json"}
    source_decisions = rows(args[5] / "decisions.jsonl")
    assert [r["source_decision"] for r in report["rows"]] == source_decisions
    missing = report["rows"][7]
    assert missing["id"] == "sample-008" and not missing["mask_available"]
    assert missing["current_candidate_checks"] is missing["parent_maxarea_reference"] is None
    assert all(p["mask_stats"] is p["point_on_mask"] is None for p in missing["planes"])
    assert missing["native_volume_statistics"]["count"] == ct.size
    for row in report["rows"]:
        assert [p["native_k"] for p in row["planes"]] == [62, 63, 64, 65, 66]
        assert row["counterfactual_window"] == audit._percentile_window(ct)
        if not row["mask_available"]: continue
        assert row["current_candidate_checks"]["clean_PNG_all_pixels_equal"]
        assert row["current_candidate_checks"]["point_roundtrip_on_mask"]
        assert [p["mask_stats"]["area_pixels"] for p in row["planes"]] == [0, 3600, 114, 0, 0]
        assert [p["point_on_mask"] for p in row["planes"]] == [False, True, True, False, False]
        assert row["parent_maxarea_reference"]["segmented_pixels"] == 6  # Existing tiny synthetic parent, never reselected.
        assert row["parent_maxarea_reference"]["center_area_over_parent_max_area"] == 19
    assert audit.verify_display(*args, out)["status"] == "passed"
    assert _guard_paths(args) == before and attempts == []


@pytest.mark.parametrize("mode", ["existing", "source", "parent", "seed_child", "seed_ancestor", "alias"])
def test_output_alias_overlap_and_overwrite_fail_before_authentication(fixed, tmp_path, monkeypatch, mode):
    args, *_ = fixed
    out = tmp_path / "audit"
    if mode == "existing": out.mkdir()
    if mode == "source": out = args[0] / "audit"
    if mode == "parent": out = args[4] / "audit"
    if mode == "seed_child": out = args[5] / "audit"
    if mode == "seed_ancestor": out = tmp_path
    if mode == "alias": out.symlink_to(args[5], target_is_directory=True)
    monkeypatch.setattr(seeded, "verify_seeded", lambda *_: pytest.fail("Overlapping output reached authentication"))
    with pytest.raises(ValueError):
        audit.audit_display(*args, out)


@pytest.mark.parametrize("mutation", ["point", "wrong_layer", "PNG", "adapter_leak"])
def test_real_seeded_verifier_blocks_repinning_wrong_inputs_before_numeric_audit(fixed, tmp_path, mutation):
    args, *_ = fixed
    package = args[5]
    if mutation in {"point", "wrong_layer"}:
        accepted = rows(package / "accepted.jsonl")
        if mutation == "point": accepted[0]["reference"]["seed"]["normalized_xy"] = [503, 502]
        else: accepted[0]["reference"]["source_k_index"] = 63
        (package / "accepted.jsonl").write_bytes(trial._lines(accepted))
    elif mutation == "PNG":
        path = package / "images/sample-001.png"
        from PIL import Image
        with Image.open(path) as im: pixels = np.array(im)
        pixels[128, 128] ^= 1; path.write_bytes(trial._png(pixels))
    else:
        path = package / "trl/candidates.jsonl"
        data = rows(path); data[0]["prompt"][0]["content"].append({"type": "text", "text": "reference bbox"})
        path.write_bytes(trial._lines(data))
    repin(package)
    with pytest.raises(ValueError):
        audit.audit_display(*args, tmp_path / "audit")
    assert not (tmp_path / "audit").exists()


def test_current_pixel_recheck_refuses_transposed_or_different_layer_decoder(fixed, tmp_path, monkeypatch):
    args, ct, _ = fixed
    header = audit._read_ct(None, None)[1]
    wrong = ct.swapaxes(0, 1)
    monkeypatch.setattr(audit, "_read_ct", lambda *_: (wrong, header))
    # Only full-volume summaries are shortened here; the actual all-pixel check
    # still compares every candidate pixel with the intentionally wrong decoder.
    monkeypatch.setattr(audit, "_native_stats", lambda x: {"count": int(np.asarray(x).size)})
    monkeypatch.setattr(audit, "_display_stats", lambda x: {"count": int(np.asarray(x).size)})
    monkeypatch.setattr(audit, "_percentile_window", lambda x: {"status": "undefined_degenerate_interval"})
    with pytest.raises(audit.DisplayAuditError, match="clean PNG axis/formula"):
        audit.audit_display(*args, tmp_path / "audit")


def test_audit_rederivation_not_manifest_repinning_controls_report_integrity(fixed, tmp_path, monkeypatch):
    args, *_ = fixed
    # Short summaries keep this exact-file/replay boundary test small. Numeric
    # formulas and the complete unshortened integration are exercised above.
    monkeypatch.setattr(audit, "_native_stats", lambda x: {"count": int(np.asarray(x).size)})
    monkeypatch.setattr(audit, "_display_stats", lambda x: {"count": int(np.asarray(x).size)})
    monkeypatch.setattr(audit, "_percentile_window", lambda x: {"status": "undefined_degenerate_interval"})
    out = tmp_path / "audit"; audit.audit_display(*args, out)
    report = json.loads((out / "audit.json").read_text()); report["rows"][0]["planes"][0]["point_on_mask"] = True
    (out / "audit.json").write_bytes(trial._encoded(report)); repin(out)
    with pytest.raises(audit.DisplayAuditError, match="rederivation"):
        audit.verify_display(*args, out)
    (out / "unexpected.png").write_bytes(b"not an output allowed by this audit")
    with pytest.raises(audit.DisplayAuditError, match="exact file"):
        audit.verify_display(*args, out)


def test_contract_binds_only_executed_old_closure_and_this_new_module():
    identity = audit.contract()
    assert set(identity["implementation_sha256"]) == set(seeded.IMPLEMENTATIONS) | {"uls_voi_display_audit.py"}
    assert len(identity["implementation_sha256"]) == 18
    assert identity["counterfactual"]["percentiles"] == [.5, 99.5]
    assert identity["counterfactual"]["method"] == "linear"
    assert identity["new_images_written"] == identity["new_QA_rows"] == identity["model_calls"] == 0
