"""Read-only numeric display/context audit of the fixed ULS VOI candidates.

This reports information lost by the existing display.  It neither selects a
better display nor writes another image, question, mask or model observation.
"""
from __future__ import annotations

import gzip
from pathlib import Path
import shutil
import stat
import struct
import tempfile

import numpy as np
from PIL import Image

from . import uls_voi_seeded as seeded

q, batch, trial = seeded.q, seeded.batch, seeded.trial
VERSION = "uls-fixed-voi-numeric-display-context-audit-1"
PURPOSE = "offline_display_and_context_information_audit"
LAYERS = (62, 63, 64, 65, 66)
WINDOW = (-500., 1500.)
PERCENTILES = (.5, 99.5)
IMPLEMENTATIONS = (*seeded.IMPLEMENTATIONS, "uls_voi_display_audit.py")


class DisplayAuditError(ValueError):
    """An authenticated input, display fact or read-only output differs."""


def _require(ok, message):
    if not ok:
        raise DisplayAuditError(message)


def contract():
    return {
        "version": VERSION, "purpose": PURPOSE,
        "implementation_sha256": {n: batch._hash(Path(__file__).with_name(n)) for n in IMPLEMENTATIONS},
        "seeded_verification_contract": seeded.contract(),
        "fixed_native_layers": list(LAYERS), "selected_native_layer": 64,
        "fixed_numeric_interval": list(WINDOW),
        "display_formula": "floor(clip((scaled+500)/2000,0,1)*255+0.5); CT[:,:,k].T",
        "loss_definitions": {
            "strict_clipping": "scaled<lo or scaled>hi; endpoints are not outside",
            "saturation": "current display code==0 or255, including endpoints and interior rounding",
            "interior_rounding": "lo<scaled<hi and display code==0 or255; endpoints counted separately",
            "in_range_quantization": "lo<=scaled<=hi; reconstruct code*(hi-lo)/255+lo; max error<=half step",
            "outside_clipping_error": "abs(scaled-clip(scaled,lo,hi)) for strictly outside values only",
        },
        "counterfactual": {
            "percentiles": list(PERCENTILES), "method": "linear",
            "population": "all finite scaled voxels of the full original CT VOI, including background/zeros",
            "selection": "fixed before any mask statistics; no mask, model, old scores or per-case optimization",
            "degenerate": "lo>=hi is undefined; no fallback percentiles or window",
            "output": "numeric clipping proxy and theoretical quantization step only; no alternative image encoding",
            "interpretation": "lower clipping alone does not prove visibility, medical quality or a preferred display",
        },
        "context": "fixed five layers for all10 CTs;45 mask observations and5 unknown-mask observations; not50 samples",
        "parent_context": "join existing authenticated maximum-area k/area only; no new layer selection or paired model comparison",
        "units": "source scalar dtype is storage type, not scanner effective bit depth; HU and metric geometry remain unverified",
        "calibration_hint": "raw NIfTI cal_min/cal_max are hints only; zero/nonfinite values do not supply a window or HU proof",
        "new_images_written": 0, "new_QA_rows": 0, "model_calls": 0, "network_requests": 0,
        "training_eligible": False, "production_eligible": False, "qualified_training_rows": 0,
        "numpy_version": np.__version__, "pillow_version": trial.PILLOW_VERSION,
    }


def _values(values):
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    _require(array.size > 0 and np.isfinite(array).all(), "Statistics require nonempty finite native values")
    return array


def _native_stats(values):
    a = _values(values)
    return {"count": int(a.size), "minimum": float(a.min()), "maximum": float(a.max()),
            "mean": float(a.mean()), "standard_deviation": float(a.std()),
            "zero_count": int(np.count_nonzero(a == 0)), "negative_count": int(np.count_nonzero(a < 0))}


def _percentile_window(ct):
    """Mask-free parameters from every finite original volume voxel, zeros included."""
    a = np.asarray(ct, dtype=np.float64).reshape(-1)
    finite = a[np.isfinite(a)]
    _require(finite.size > 0, "No finite full-VOI voxels for fixed percentiles")
    lo, hi = np.percentile(finite, PERCENTILES, method="linear")
    return {"status": "defined" if lo < hi else "undefined_degenerate_interval",
            "lower": float(lo), "upper": float(hi), "percentiles": list(PERCENTILES), "method": "linear",
            "population_count": int(a.size), "finite_count": int(finite.size),
            "nonfinite_count": int(a.size - finite.size), "zeros_included": True,
            "mask_used_to_select_parameters": False, "model_used_to_select_parameters": False}


def _clip_proxy(values, window):
    """Only a native numeric proxy; this does not encode alternate pixels."""
    a = _values(values)
    if window["status"] != "defined":
        return {"status": "undefined_degenerate_interval", "count": int(a.size),
                "strict_below_count": None, "strict_above_count": None,
                "strict_below_fraction": None, "strict_above_fraction": None,
                "inside_fraction": None, "theoretical_quantization_step": None}
    lo, hi = window["lower"], window["upper"]
    _require(np.isfinite([lo, hi]).all() and lo < hi, "Invalid counterfactual interval")
    below, above = int(np.count_nonzero(a < lo)), int(np.count_nonzero(a > hi))
    return {"status": "defined", "count": int(a.size), "strict_below_count": below,
            "strict_above_count": above, "strict_below_fraction": below / a.size,
            "strict_above_fraction": above / a.size, "inside_fraction": (a.size - below - above) / a.size,
            "theoretical_quantization_step": float((hi - lo) / 255.)}


def _current_pixels(values):
    return np.floor(np.clip((np.asarray(values, dtype=np.float64) + 500.) / 2000., 0, 1) * 255. + .5).astype(np.uint8)


def _display_stats(values):
    a = _values(values); lo, hi = WINDOW
    pixels = _current_pixels(a)
    below, above = a < lo, a > hi
    inside, interior = (a >= lo) & (a <= hi), (a > lo) & (a < hi)
    lower_equal, upper_equal = int(np.count_nonzero(a == lo)), int(np.count_nonzero(a == hi))
    zero, full = pixels == 0, pixels == 255
    zero_inside = int(np.count_nonzero(interior & zero)); full_inside = int(np.count_nonzero(interior & full))
    below_count, above_count = int(below.sum()), int(above.sum())
    zero_count, full_count = int(zero.sum()), int(full.sum())
    _require(zero_count == below_count + lower_equal + zero_inside
             and full_count == above_count + upper_equal + full_inside, "Saturation partition differs")
    step = (hi - lo) / 255.
    reconstructed = pixels[inside].astype(np.float64) * step + lo
    error = np.abs(reconstructed - a[inside])
    outside = below | above
    clipped_error = np.abs(a[outside] - np.clip(a[outside], lo, hi))
    bound = step / 2
    _require(not error.size or float(error.max()) <= bound + 1e-10, "In-range rounding bound differs")
    return {
        "count": int(a.size), "strict_below_count": below_count, "strict_above_count": above_count,
        "strict_below_fraction": below_count / a.size, "strict_above_fraction": above_count / a.size,
        "equal_lower_count": lower_equal, "equal_upper_count": upper_equal,
        "png_zero_count": zero_count, "png_255_count": full_count,
        "png_zero_fraction": zero_count / a.size, "png_255_fraction": full_count / a.size,
        "interior_rounding_zero_count": zero_inside, "interior_rounding_255_count": full_inside,
        "inside_count": int(inside.sum()), "distinct_display_codes": int(np.count_nonzero(np.bincount(pixels, minlength=256))),
        "in_range_quantization": {"count": int(error.size), "step": step, "absolute_error_bound": bound,
            "maximum_absolute_error": float(error.max()) if error.size else None,
            "mean_absolute_error": float(error.mean()) if error.size else None, "bound_verified": True},
        "outside_clipping_error": {"count": int(clipped_error.size),
            "maximum_absolute_error": float(clipped_error.max()) if clipped_error.size else None,
            "mean_absolute_error": float(clipped_error.mean()) if clipped_error.size else None},
    }


def _read_ct(source, pair):
    return trial._load_nifti(trial._file(source, pair["ct_path"]))


def _read_mask(source, pair):
    return trial._load_nifti(trial._file(source, pair["mask_path"]))


def _cal_hint(path, header):
    # A bounded read of two raw header fields, not another NIfTI decoder.
    with gzip.open(path, "rb") as stream:
        raw = stream.read(136)
    _require(len(raw) == 136, "Short NIfTI display-hint header")
    cal_max, cal_min = struct.unpack_from(("<" if header["endianness"] == "little" else ">") + "2f", raw, 124)
    finite = bool(np.isfinite([cal_min, cal_max]).all())
    return {"cal_min_raw": float(cal_min) if np.isfinite(cal_min) else None,
            "cal_max_raw": float(cal_max) if np.isfinite(cal_max) else None,
            "finite": finite, "nonzero_ordered_interval": finite and cal_min < cal_max and (cal_min != 0 or cal_max != 0),
            "used_to_select_display": False, "HU_calibration_proof": False}


def _tree(root):
    return {name: pin | {"mode": stat.S_IMODE((root / name).stat().st_mode)}
            for name, pin in trial._snapshot(root).items()}


def _file_pin(path):
    before = path.stat(); sha = batch._hash(path); after = path.stat()
    _require((before.st_size, before.st_mtime_ns, before.st_mode) == (after.st_size, after.st_mtime_ns, after.st_mode),
             "Input changed while fingerprinting")
    return {"bytes": after.st_size, "sha256": sha, "mtime_ns": after.st_mtime_ns, "mode": stat.S_IMODE(after.st_mode)}


def _capture(roots, files):
    return {"trees": {name: _tree(path) for name, path in roots.items()},
            "files": {name: _file_pin(path) for name, path in files.items()}}


def _content_pins(state):
    def content(pin): return {k: v for k, v in pin.items() if k in ("bytes", "sha256")}
    return {"trees": {name: {p: content(pin) for p, pin in tree.items()} for name, tree in state["trees"].items()},
            "files": {name: content(pin) for name, pin in state["files"].items()}}


def _output(acquisition, candidates, official_split, benchmark, parent_package, package, output):
    output = seeded._output(acquisition, candidates, official_split, benchmark, parent_package, output)
    package = trial._root(package)
    _require(not output.is_relative_to(package) and not package.is_relative_to(output), "Audit output overlaps seeded candidates")
    return output


def _candidate_checks(package, row, ct, mask):
    reference = row["reference"]
    plane, target = ct[:, :, 64].T, mask[:, :, 64].T
    normalized, inverse = seeded._point_xy([128, 128], [256, 256])
    _require(reference["source_k_index"] == 64 and reference["seed"]["native_voxel_index"] == [128, 128, 64]
             and normalized == reference["seed"]["normalized_xy"] == [502, 502]
             and inverse == [128, 128] and target[128, 128] == 1, "Candidate fixed seed/plane differs")
    with Image.open(trial._file(package, row["images"][0])) as image:
        _require(image.mode == "L" and image.size == (256, 256)
                 and np.array_equal(np.asarray(image), _current_pixels(plane)), "Current clean PNG axis/formula differs")
    with Image.open(trial._file(package, reference["reference_mask"])) as image:
        _require(image.mode == "L" and np.array_equal(np.asarray(image), target.astype(np.uint8)), "Current reference mask differs")
    ys, xs = np.nonzero(target)
    pixel = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    _require(pixel == reference["pixel_bbox"] and int(target.sum()) == reference["segmented_pixels"], "Current reference outer frame differs")
    return {"native_k": 64, "axis": "CT[:,:,64].T; column=i,row=j", "clean_PNG_all_pixels_equal": True,
            "mask_all_pixels_equal": True, "outer_frame_equal": True, "point_roundtrip_on_mask": True,
            "normalized_point_xy": normalized, "point_or_mask_overlay": False,
            "image_sha256": row["image_sha256"], "segmented_pixels": int(target.sum())}


def _derive(acquisition, candidates, official_split, benchmark, parent_package, package):
    frozen = contract()
    source, parent, package = map(trial._root, (acquisition, parent_package, package))
    roots = {"source": source, "parent_package": parent, "seeded_package": package,
             "development": trial._root(batch.DEVELOPMENT_ROOT)}
    files = {name: trial._path(path) for name, path in
             (("candidates", candidates), ("official_split", official_split), ("benchmark", benchmark))}
    files.update({"implementation/" + n: Path(__file__).with_name(n) for n in IMPLEMENTATIONS})
    before = _capture(roots, files)
    verified = seeded.verify_seeded(source, candidates, official_split, benchmark, parent, package)
    _require(verified["accepted"] == 9 and verified["decisions"] == 10, "Audit requires all fixed ten decisions and nine references")
    accepted = {r["id"]: r for r in seeded._read_rows(package / "accepted.jsonl")}
    parents = {r["id"]: r for r in seeded._read_rows(parent / "accepted.jsonl")}
    decisions = seeded._read_rows(package / "decisions.jsonl")
    pairs = {p["source_lesion_id"]: p for p in trial._json(source / ("resolved-pairs.json" if (source / "resolved-pairs.json").exists() else "pairs.json"))["pairs"]}
    rows = []
    for decision in decisions:
        pair = pairs[decision["source_lesion_id"]]
        ct, header = _read_ct(source, pair)
        _require(ct.shape == seeded.SHAPE and np.isfinite(ct).all(), "Fixed CT shape/finite values differ")
        window = _percentile_window(ct)  # No mask argument; frozen population includes every finite voxel.
        mask, mask_header = _read_mask(source, pair) if decision["id"] in accepted else (None, None)
        if mask is not None:
            _require(mask.shape == ct.shape and np.isin(mask, [0., 1.]).all()
                     and header["affine_RAS_native"] == mask_header["affine_RAS_native"], "Native mask grid differs")
        else:
            _require(decision["id"] == "sample-008" and pair["mask_path"] is None, "Only frozen missing-mask008 may lack references")
        planes = []
        for k in LAYERS:
            plane = ct[:, :, k].T
            target = mask[:, :, k].T.astype(bool) if mask is not None else None
            foreground = plane[target] if target is not None else None
            planes.append({"native_k": k, "numeric_statistics": _native_stats(plane),
                "current_fixed_display": _display_stats(plane), "counterfactual_proxy": _clip_proxy(plane, window),
                "point_on_mask": bool(target[128, 128]) if target is not None else None,
                "mask_stats": None if target is None else {
                    "area_pixels": int(target.sum()),
                    "numeric_statistics": _native_stats(foreground) if foreground.size else None,
                    "current_fixed_display": _display_stats(foreground) if foreground.size else None,
                    "counterfactual_proxy": _clip_proxy(foreground, window) if foreground.size else None}})
        parent_reference = parents.get(decision["id"], {}).get("reference")
        parent_context = None if parent_reference is None else {
            "source_k_index": parent_reference["source_k_index"], "segmented_pixels": parent_reference["segmented_pixels"],
            "fixed_center_k_distance": abs(64 - parent_reference["source_k_index"]),
            "center_area_over_parent_max_area": int(mask[:, :, 64].sum()) / parent_reference["segmented_pixels"],
            "semantics": "existing old-task reference geometry only; not current input, new selection or quality score"}
        rows.append({"id": decision["id"], "source_lesion_id": decision["source_lesion_id"],
            "source_filename_prefix": decision["source_filename_prefix"], "source_decision": decision,
            "scope": "accepted_seeded_reference" if mask is not None else "source_CT_only_mask_unavailable",
            "mask_available": mask is not None,
            "source_header": header | {"cal_hint": _cal_hint(trial._file(source, pair["ct_path"]), header),
                "storage_type_not_scanner_effective_bit_depth": True, "clinical_HU_calibration_verified": False},
            "native_volume_statistics": _native_stats(ct), "current_fixed_volume": _display_stats(ct),
            "counterfactual_window": window, "counterfactual_volume_proxy": _clip_proxy(ct, window),
            "current_candidate_checks": _candidate_checks(package, accepted[decision["id"]], ct, mask) if mask is not None else None,
            "parent_maxarea_reference": parent_context, "planes": planes})
    _require(_capture(roots, files) == before and contract() == frozen, "Inputs/implementation changed during read-only audit")
    return {
        "version": VERSION, "purpose": PURPOSE, "status": "complete", "source_decision_count": len(rows),
        "candidate_reference_count": len(accepted), "numeric_plane_observations": sum(len(r["planes"]) for r in rows),
        "mask_plane_observations": sum(p["mask_stats"] is not None for r in rows for p in r["planes"]),
        "input_pins": _content_pins(before), "seeded_verification": verified, "rows": rows,
        "fixed_native_layers": list(LAYERS), "fixed_numeric_interval": list(WINDOW),
        "same_source_groups_as_previous_candidates": True, "new_source_groups": 0,
        "reliable_patient_count": None, "clinical_exam_count": None,
        "context_observations_are_new_samples": False, "display_preference_selected": False,
        "clinical_HU_calibration_verified": False, "visual_answerability_independently_verified": False,
        "training_eligible": False, "production_eligible": False, "qualified_training_rows": 0,
        "model_calls": 0, "network_requests": 0, "new_images_written": 0, "new_QA_rows": 0, "training_started": False,
    }, frozen


def _artifacts(report, frozen):
    artifacts = {"audit.json": trial._encoded(report), "contract.json": trial._encoded(frozen)}
    files = {name: {"bytes": len(raw), "sha256": trial._sha(raw)} for name, raw in sorted(artifacts.items())}
    manifest = {"version": VERSION, "purpose": PURPOSE, "files": files,
                "fullset_sha256": trial._sha(trial._encoded(files)), "qualified_training_rows": 0,
                "training_eligible": False, "production_eligible": False}
    return artifacts | {"manifest.json": trial._encoded(manifest)}


def audit_display(acquisition, candidates, official_split, benchmark, parent_package, package, output):
    """Write a new three-JSON numeric audit, authenticating all source candidates."""
    output = _output(acquisition, candidates, official_split, benchmark, parent_package, package, output)
    _require(not output.exists(), "Audit output must be new; overwrite forbidden")
    report, frozen = _derive(acquisition, candidates, official_split, benchmark, parent_package, package)
    output.parent.mkdir(parents=True, exist_ok=True); trial._path(output)
    stage = Path(tempfile.mkdtemp(prefix=".uls-display-audit-", dir=output.parent))
    try:
        for name, raw in _artifacts(report, frozen).items():
            (stage / name).write_bytes(raw)
        trial._path(output); trial._publish(stage, output)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    return report


def verify_display(acquisition, candidates, official_split, benchmark, parent_package, package, output):
    """Recompute every numeric result and compare exact files, without inference."""
    output = trial._root(_output(acquisition, candidates, official_split, benchmark, parent_package, package, output))
    before = _tree(output)
    report, frozen = _derive(acquisition, candidates, official_split, benchmark, parent_package, package)
    expected = _artifacts(report, frozen)
    _require(set(before) == set(expected), "Audit exact file inventory differs")
    for name, raw in expected.items():
        _require(trial._file(output, name).read_bytes() == raw, "Numeric audit rederivation differs: " + name)
    _require(_tree(output) == before, "Audit changed during verification")
    return {"version": VERSION, "status": "passed", "audit_sha256": before["audit.json"]["sha256"],
            "manifest_sha256": before["manifest.json"]["sha256"], "source_decision_count": 10,
            "candidate_reference_count": 9, "numeric_plane_observations": 50, "mask_plane_observations": 45,
            "inputs_unchanged": True, "output_unchanged": True, "model_calls": 0, "network_requests": 0,
            "new_images_written": 0, "new_QA_rows": 0, "training_eligible": False, "qualified_training_rows": 0}
