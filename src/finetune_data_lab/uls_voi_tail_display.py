"""A fixed full-source-range display alternative for existing seeded CT VOIs.

Only display pixels change.  Source values stay in the immutable NIfTI inputs;
an 8-bit rendering is still lossy and is not a clinical window or HU calibration.
The same source groups remain development-only, with no training approval.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import shutil
import stat
import tempfile

import numpy as np

from . import uls_voi_seeded as seeded

q, batch, trial = seeded.q, seeded.batch, seeded.trial
VERSION = "uls-source-seeded-full-range-display-1"
SPLIT, QUESTION = seeded.SPLIT, seeded.QUESTION
SEEDED_MANIFEST = "d9481235c5aa9a3e90e48ea96c414078192871733a3bac3b5afdef3442931511"
IMPLEMENTATIONS = (*seeded.IMPLEMENTATIONS, "uls_voi_tail_display.py")
OLD_STEP = 2000. / 255.


class TailDisplayError(ValueError):
    """A source, fixed task, display, lineage or immutable package differs."""


def _require(ok, message):
    if not ok:
        raise TailDisplayError(message)


def contract():
    return {
        "version": VERSION, "purpose": "source_supervised_preprocessing_candidates",
        "implementation_sha256": {n: batch._hash(Path(__file__).with_name(n)) for n in IMPLEMENTATIONS},
        "seeded_verification_contract": seeded.contract(),
        "seeded_package_manifest_sha256": SEEDED_MANIFEST,
        "source_manifest_sha256": q.SOURCE_MANIFEST,
        "parent_package_manifest_sha256": q.PACKAGE_MANIFEST,
        "selection": "same fixed nine accepted seeded rows in original order; retain all ten decisions; no replacements",
        "split": SPLIT, "intended_split": "train", "fixed_decisions": batch.COUNT,
        "shape_ijk": list(seeded.SHAPE), "source_k_index": 64,
        "native_seed_ijk": list(seeded.SEED), "normalized_seed_xy": [502, 502],
        "question": QUESTION,
        "task_preservation": "same source volume, layer, transpose, point, question, original mask and bbox answer as seeded control",
        "display": {
            "parameter_population": "every finite scaled voxel of the full original CT VOI, including zero and unknown background",
            "parameters": "lo=min(full original CT); hi=max(full original CT); no mask, model, percentiles or case optimization",
            "mapping": "floor((scaled-lo)/(hi-lo)*255+0.5); no offset, clipping, crop, flip, resize or interpolation",
            "rejection": "empty/nonfinite volume, nonfinite span, or hi<=lo; no fallback window",
            "plane": "CT[:,:,64].T; single clean grayscale PNG; no point or mask overlay",
            "range": "source numeric values, not verified HU; zero is not known padding",
            "loss": "8-bit is lossy quantization; source full precision remains in original immutable NIfTI",
            "tradeoff": "zero strict clipping is not visual benefit; full-range quantization can be coarser than old2000/255",
            "parameters_fixed_before_mask_statistics": True,
        },
        "isolation": "full seeded/parent gates reverified; actual new PNGs independently checked against fixed v8",
        "control": "immutable seeded PNG digest and task/reference identity bound per row; control not another training input",
        "new_source_groups": 0, "new_reference_samples": 0,
        "development_only": True, "model_calls": 0, "network_requests": 0, "training_started": False,
        "training_eligible": False, "production_eligible": False, "qualified_training_rows": 0,
        "clinical_truth_verified": False, "visual_answerability_independently_verified": False,
        "clinical_HU_calibration_verified": False, "medical_display_benefit_verified": False,
        "numpy_version": np.__version__, "pillow_version": trial.PILLOW_VERSION,
    }


def _values(values):
    array = np.asarray(values, dtype=np.float64)
    _require(array.size > 0 and np.isfinite(array).all(), "Full-range display requires nonempty finite values")
    return array


def _full_range_window(ct):
    """Freeze full-volume parameters without accepting a mask or model result."""
    values = _values(ct)
    lo, hi = float(values.min()), float(values.max())
    with np.errstate(over="ignore", invalid="ignore"):
        span = np.float64(hi) - np.float64(lo)
    _require(np.isfinite(span) and span > 0, "Full-source interval is degenerate or nonfinite; no fallback")
    return {
        "lower": lo, "upper": hi, "span": float(span), "population_count": int(values.size),
        "finite_count": int(values.size), "nonfinite_count": 0, "zeros_included": True,
        "population": "full_original_scaled_CT_VOI",
        "mask_used_to_select_parameters": False, "model_used_to_select_parameters": False,
        "percentiles_used": False, "offset_correction_applied": False,
        "clinical_HU_calibration_verified": False,
    }


def _pixels(values, window):
    values = _values(values)
    lo, hi, span = window["lower"], window["upper"], window["span"]
    _require(np.isfinite([lo, hi, span]).all() and lo < hi and span == hi - lo,
             "Frozen display interval is invalid")
    _require(float(values.min()) >= lo and float(values.max()) <= hi,
             "Source values outside frozen full-source interval; no silent clipping")
    pixels = np.floor((values - lo) / span * 255. + .5)
    _require(np.isfinite(pixels).all() and (pixels >= 0).all() and (pixels <= 255).all(),
             "Full-range display codes outside uint8")
    return pixels.astype(np.uint8)


def _statistics(values, window):
    """Separate endpoint saturation/interior rounding from strict clipping."""
    values = _values(values).reshape(-1)
    pixels = _pixels(values, window)
    lo, hi, step = window["lower"], window["upper"], window["span"] / 255.
    lower_equal, upper_equal = values == lo, values == hi
    interior = (values > lo) & (values < hi)
    zero, full = pixels == 0, pixels == 255
    error = np.abs(pixels.astype(np.float64) * step + lo - values)
    tolerance = max(1e-10, np.finfo(np.float64).eps * max(abs(lo), abs(hi), step) * 16)
    _require(float(error.max()) <= step / 2. + tolerance, "Full-range quantization exceeds half-step bound")
    return {
        "count": int(values.size), "minimum": float(values.min()), "maximum": float(values.max()),
        "strict_below_count": int(np.count_nonzero(values < lo)),
        "strict_above_count": int(np.count_nonzero(values > hi)),
        "strict_clipping_count": 0, "strict_clipping_fraction": 0.,
        "equal_lower_count": int(lower_equal.sum()), "equal_upper_count": int(upper_equal.sum()),
        "png_zero_count": int(zero.sum()), "png_255_count": int(full.sum()),
        "interior_rounding_zero_count": int(np.count_nonzero(interior & zero)),
        "interior_rounding_255_count": int(np.count_nonzero(interior & full)),
        "distinct_display_codes": int(np.unique(pixels).size),
        "quantization_step": step, "half_step_bound": step / 2.,
        "maximum_absolute_reconstruction_error": float(error.max()),
        "mean_absolute_reconstruction_error": float(error.mean()),
        "roundoff_tolerance": tolerance, "half_step_bound_verified": True,
        "old_fixed_quantization_step": OLD_STEP, "coarser_than_old_fixed_step": step > OLD_STEP,
        "lossless": False,
    }


def _render(ct):
    """Render the same native plane; full-volume extrema can be on other layers."""
    _require(np.asarray(ct).shape == seeded.SHAPE, "Fixed source shape differs")
    window = _full_range_window(ct)
    plane = np.asarray(ct)[:, :, 64].T
    pixels = _pixels(plane, window)
    return trial._png(pixels), {
        "version": VERSION, "window": window, "width": 256, "height": 256,
        "source_numeric_interval": [window["lower"], window["upper"]],
        "full_volume": _statistics(ct, window), "center_plane": _statistics(plane, window),
        "quantization_is_lossless": False, "original_source_full_precision_preserved": True,
        "clinical_HU_calibration_verified": False, "intensity_offset_correction": False,
        "parameters_fixed_before_mask_statistics": True,
        "crop": False, "flip": False, "rotation": False, "interpolation": False,
        "mask_overlay": False, "point_overlay": False,
    }


def _tree(root):
    return {name: pin | {"mode": stat.S_IMODE((root / name).stat().st_mode)}
            for name, pin in trial._snapshot(root).items()}


def _capture(roots, metadata):
    return {"trees": {name: _tree(root) for name, root in roots.items()},
            "files": {str(path): {"sha256": batch._hash(path), "bytes": path.stat().st_size,
                                 "mtime_ns": path.stat().st_mtime_ns, "mode": stat.S_IMODE(path.stat().st_mode)}
                      for path in (*metadata, *(Path(__file__).with_name(n) for n in IMPLEMENTATIONS))}}


def _output(acquisition, candidates, official_split, benchmark, parent_package, seeded_package, output):
    output = seeded._output(acquisition, candidates, official_split, benchmark, parent_package, output)
    control = trial._root(seeded_package)
    _require(not output.is_relative_to(control) and not control.is_relative_to(output),
             "Output overlaps immutable seeded control")
    return output


def _control(row, png, mask_png, reference, pair):
    _require(row["qa"] == {"question": QUESTION, "answer": json.dumps(reference["normalized_bbox"], separators=(",", ":"))},
             "Seeded control task question/answer differs")
    _require(row["image_sha256"] == trial._sha(png), "Seeded control image is not the fixed old display")
    old = row["reference"]
    _require(all(old[key] == value for key, value in reference.items()), "Seeded control source/task reference differs")
    _require(old["source_ct_sha256"] == pair["ct_sha256"] and old["source_mask_sha256"] == pair["mask_sha256"]
             and old["mask_sha256"] == trial._sha(mask_png), "Seeded control source CT/mask identity differs")
    return {
        "seeded_package_manifest_sha256": SEEDED_MANIFEST, "sample_id": row["id"],
        "package_relative_image": row["images"][0], "image_sha256": row["image_sha256"],
        "source_ct_sha256": pair["ct_sha256"], "source_mask_sha256": pair["mask_sha256"],
        "source_lesion_id": old["source_lesion_id"], "source_k_index": old["source_k_index"],
        "seed": deepcopy(old["seed"]), "qa": deepcopy(row["qa"]),
        "pixel_bbox": list(old["pixel_bbox"]), "normalized_bbox": list(old["normalized_bbox"]),
        "control_is_training_input": False,
    }


def _derive(acquisition, candidates, official_split, benchmark, parent_package, seeded_package):
    frozen = contract()
    source, parent, control = (trial._root(path) for path in (acquisition, parent_package, seeded_package))
    metadata = tuple(trial._path(p) for p in (candidates, official_split, benchmark))
    roots = {"source": source, "parent": parent, "seeded": control, "development": trial._root(batch.DEVELOPMENT_ROOT)}
    before = _capture(roots, metadata)
    _require(batch._hash(trial._file(control, "manifest.json")) == SEEDED_MANIFEST,
             "Fixed seeded control manifest differs")
    verified = seeded.verify_seeded(source, *metadata, parent, control)
    _require(verified["accepted"] == q.COUNT and verified["decisions"] == batch.COUNT,
             "All nine fixed seeded controls and ten decisions are required")
    _, pins, input_roots = q._inputs(source, *metadata, parent)
    rows = seeded._read_rows(control / "accepted.jsonl")
    decisions = deepcopy(seeded._read_rows(control / "decisions.jsonl"))
    _require(len(rows) == q.COUNT and len({r["id"] for r in rows}) == q.COUNT,
             "Seeded control references are incomplete or duplicated")
    by_id = {row["id"]: row for row in rows}
    pairs = {pair["source_lesion_id"]: pair for pair in trial._json(source / (
        "resolved-pairs.json" if (source / "resolved-pairs.json").exists() else "pairs.json"))["pairs"]}
    prepared = {}
    for decision in decisions:
        decision["seeded_control_status"] = decision["status"]
        decision["display_version"] = VERSION
        if decision["id"] not in by_id:
            _require(decision["reasons"], "Missing-mask control has no quarantine reason")
            continue
        _require(not decision["reasons"], "Accepted seeded control carries rejection reasons")
        row = by_id[decision["id"]]
        pair = pairs[row["reference"]["source_lesion_id"]]
        try:
            _require(pair["status"] == batch.ACQUIRED, "Original paired source unavailable")
            ct, mask, _ = seeded._read_pair(source, pair)
            png, display = _render(ct)  # Parameters and source/plane stats do not accept a mask.
            old_png, mask_png, fixed_reference = seeded._plane(ct, mask)
            lineage = _control(row, old_png, mask_png, fixed_reference, pair)
            _require(trial._file(control, row["images"][0]).read_bytes() == old_png,
                     "Immutable seeded control PNG bytes differ")
            target_values = ct[:, :, 64].T[mask[:, :, 64].T.astype(bool)]
            display["target_mask_statistics_after_parameters_frozen"] = _statistics(target_values, display["window"])
            display["target_statistics_used_for_parameter_selection"] = False
            reference = deepcopy(row["reference"])
            reference["seeded_control_display_receipt"] = deepcopy(reference["display_receipt"])
            reference["display_receipt"] = display
            reference["display_control"] = lineage
            prepared[row["id"]] = (png, mask_png, reference, lineage)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            decision["reasons"].append("full_range_display_validation:" + str(exc))
    with tempfile.TemporaryDirectory(prefix="uls-full-range-v8-") as directory:
        records = []
        for decision in decisions:
            if decision["reasons"]:
                continue
            png = prepared[decision["id"]][0]
            path = Path(directory) / (decision["id"] + ".png"); path.write_bytes(png)
            records.append(batch.EvidenceRecord(
                id=decision["id"], source="ULS23-v1.0.1-bone", source_id=decision["source_lesion_id"],
                url="https://zenodo.org/records/10035161", license="CC BY-NC-SA4.0",
                evidence="Original source mask and project-verified target point; full-source-range display; not independent medical truth",
                images=[batch.ImageRef(path=str(path), sha256=trial._sha(png))],
                group_id=decision["source_filename_prefix"]))
        kept, issues = batch.quality.exclude_benchmark_groups(records, trial._json(metadata[2]))
        kept_ids = {row.id for row in kept}
        for decision in decisions:
            if not decision["reasons"] and decision["id"] not in kept_ids:
                decision["reasons"].append("full_range_PNG_benchmark_connected_group")
    artifacts, accepted = {}, []
    for decision in decisions:
        decision["status"] = "quarantined" if decision["reasons"] else "engineering_candidate"
        if decision["reasons"]:
            continue
        png, mask_png, reference, lineage = prepared[decision["id"]]
        row = deepcopy(by_id[decision["id"]])
        image_path, mask_path = row["images"][0], reference["reference_mask"]
        artifacts[image_path] = png; artifacts[mask_path] = mask_png
        row.update(image_sha256=trial._sha(png), reference=reference, display_lineage=lineage,
                   development_only=True, display_version=VERSION)
        accepted.append(row)
    trl = [{"prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTION}]}],
            "completion": [{"role": "assistant", "content": [{"type": "text", "text": row["qa"]["answer"]}]}],
            "images": row["images"]} for row in accepted]
    factory = [{"conversations": [{"from": "human", "value": "<image>" + QUESTION},
                {"from": "gpt", "value": row["qa"]["answer"]}], "images": row["images"]} for row in accepted]
    report = {
        "version": VERSION, "purpose": "source_supervised_preprocessing_candidates",
        "status": "complete" if len(accepted) == batch.COUNT else "partial",
        "accepted": len(accepted), "rejected": batch.COUNT - len(accepted), "decisions": batch.COUNT,
        "source_manifest_sha256": q.SOURCE_MANIFEST, "parent_package_manifest_sha256": q.PACKAGE_MANIFEST,
        "seeded_package_manifest_sha256": SEEDED_MANIFEST,
        "source_inventory": trial._inventory(pins["source_files"]),
        "parent_package_inventory": trial._inventory(pins["package_files"]),
        "seeded_package_inventory": trial._inventory(trial._snapshot(control)),
        "metadata_sha256": {name: batch._hash(path) for name, path in zip(("candidates", "official_split", "benchmark"), metadata, strict=True)},
        "rejection_reasons": dict(sorted(Counter(reason for d in decisions for reason in d["reasons"]).items())),
        "source_prefix_count": len({d["source_filename_prefix"] for d in decisions}),
        "same_source_groups_as_seeded_control": True, "new_source_groups": 0, "new_reference_samples": 0,
        "reliable_patient_count": None, "clinical_exam_count": None, "development_only": True,
        "conditioning_required": True, "fixed_native_seed_ijk": list(seeded.SEED), "fixed_normalized_seed_xy": [502, 502],
        "single_variable_display_alternative": True, "paired_model_improvement_measured": False,
        "new_PNG_benchmark_gate_executed": True, "benchmark_PNG_exclusion_issues": issues,
        "parent_official_test_development_native_duplicate_gates_reverified": True,
        "source_license": "CC BY-NC-SA4.0", "source_use_eligibility": "undetermined",
        "clinical_truth_verified": False, "visual_answerability_independently_verified": False,
        "clinical_HU_calibration_verified": False, "medical_display_benefit_verified": False,
        "training_eligible": False, "production_eligible": False, "qualified_training_rows": 0,
        "model_calls": 0, "network_requests": 0, "training_started": False,
    }
    for name, records in (("accepted.jsonl", accepted), ("decisions.jsonl", decisions),
                          ("rejected.jsonl", [d for d in decisions if d["reasons"]]),
                          ("trl/candidates.jsonl", trl), ("llamafactory/candidates.jsonl", factory)):
        artifacts[name] = trial._lines(records)
    artifacts.update({"contract.json": trial._encoded(frozen), "batch.json": trial._encoded(report),
                      "source-license.txt": trial._file(control, "source-license.txt").read_bytes()})
    q._unchanged(pins, input_roots, frozen["seeded_verification_contract"]["parent_verification_contract"])
    _require(_capture(roots, metadata) == before and contract() == frozen,
             "Full-range display input or implementation changed during derivation")
    return report, artifacts


def _manifest(report, artifacts):
    files = {name: {"bytes": len(raw), "sha256": trial._sha(raw)} for name, raw in sorted(artifacts.items())}
    return {"version": VERSION, "purpose": "source_supervised_preprocessing_candidates", "split": SPLIT,
            "intended_split": "train", "contract": contract(), "files": files,
            "fullset_sha256": trial._sha(trial._encoded(files)),
            "source_manifest_sha256": report["source_manifest_sha256"],
            "parent_package_manifest_sha256": report["parent_package_manifest_sha256"],
            "seeded_package_manifest_sha256": SEEDED_MANIFEST,
            "development_only": True, "new_reference_samples": 0,
            "qualified_training_rows": 0, "training_eligible": False, "production_eligible": False}


def build_tail_display(acquisition, candidates, official_split, benchmark, parent_package, seeded_package, output):
    """Write a new display alternative, preserving the authenticated old task."""
    output = _output(acquisition, candidates, official_split, benchmark, parent_package, seeded_package, output)
    _require(not output.exists(), "Output must be new; overwrite forbidden")
    report, artifacts = _derive(acquisition, candidates, official_split, benchmark, parent_package, seeded_package)
    output.parent.mkdir(parents=True, exist_ok=True); trial._path(output)
    stage = Path(tempfile.mkdtemp(prefix=".uls-full-range-", dir=output.parent))
    try:
        for name, raw in artifacts.items():
            path = stage / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(raw)
        (stage / "manifest.json").write_bytes(trial._encoded(_manifest(report, artifacts)))
        trial._path(output); trial._publish(stage, output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return report


def verify_tail_display(acquisition, candidates, official_split, benchmark, parent_package, seeded_package, package):
    """Fully rederive source pixels, lineage, preserved task and exact inventory."""
    package = trial._root(_output(acquisition, candidates, official_split, benchmark, parent_package, seeded_package, package))
    before = _tree(package)
    raw = trial._file(package, "manifest.json").read_bytes()
    manifest = trial._json(package / "manifest.json")
    report, expected = _derive(acquisition, candidates, official_split, benchmark, parent_package, seeded_package)
    _require(raw == trial._encoded(_manifest(report, expected)), "Full-range manifest contract/input lineage differs")
    inventory = {name: {key: value for key, value in pin.items() if key in ("bytes", "sha256")} for name, pin in before.items()}
    _require(inventory == manifest["files"] | {"manifest.json": {"bytes": len(raw), "sha256": trial._sha(raw)}},
             "Full-range exact file inventory differs")
    for name, data in expected.items():
        _require(trial._file(package, name).read_bytes() == data, "Full-range source replay differs: " + name)
    _require(_tree(package) == before, "Full-range output changed during verification")
    return {"version": VERSION, "status": "passed", "batch_status": report["status"],
            "accepted": report["accepted"], "rejected": report["rejected"], "decisions": batch.COUNT,
            "package_manifest_sha256": trial._sha(raw), "source_manifest_sha256": q.SOURCE_MANIFEST,
            "parent_package_manifest_sha256": q.PACKAGE_MANIFEST, "seeded_package_manifest_sha256": SEEDED_MANIFEST,
            "source_unchanged": True, "parent_package_unchanged": True, "seeded_control_unchanged": True,
            "package_unchanged": True, "conditioning_required": True, "new_PNG_benchmark_gate_executed": True,
            "training_eligible": False, "production_eligible": False, "qualified_training_rows": 0,
            "model_calls": 0, "network_requests": 0, "training_started": False}
