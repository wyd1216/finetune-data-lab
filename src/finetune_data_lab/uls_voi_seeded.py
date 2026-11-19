"""Source-verified point-conditioned CT candidates; no training approval.

The old maximum-area package remains an immutable parent.  This independent
recipe uses the original VOI center plane and a project-derived, mask-verified
target point; it does not recover the author's original click coordinates.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from . import uls_voi_quality as q

batch, trial = q.batch, q.trial
VERSION = "uls-source-seeded-center-plane-voi-candidates-1"
SPLIT = "train_candidate_only"
SHAPE = (256, 256, 128)
SEED = (128, 128, 64)
SEED_SPACE = "full_image_normalized_0_1000"
QUESTION = (
    "请定位这张预定位 CT 横断面图中包含给定目标点的同一个骨病灶，目标点坐标为 [502,502]。"
    "该点仅用于选择目标，不是框角点。请用紧致矩形框完整覆盖该目标病灶的可辨识范围，"
    "不将整块骨骼或无关邻近结构合并；无法可靠界定时输出 null。"
    "以完整图像左上角为原点，x 向右、y 向下，点与框坐标按图像宽高归一化至 0–1000。"
    "能够定位时仅输出四整数数组 [xmin,ymin,xmax,ymax]；最小边向下取整，最大边向上取整。"
)
IMPLEMENTATIONS = tuple(dict.fromkeys((*q.IMPLEMENTATIONS, "uls_voi_seeded.py")))


class SeededError(ValueError):
    """A fixed point, source, display or point-conditioned artifact differs."""


def _require(ok, message):
    if not ok:
        raise SeededError(message)


def contract():
    return {
        "version": VERSION,
        "implementation_sha256": {n: batch._hash(Path(__file__).with_name(n)) for n in IMPLEMENTATIONS},
        "parent_verification_contract": q.contract(),
        "source_manifest_sha256": q.SOURCE_MANIFEST,
        "parent_package_manifest_sha256": q.PACKAGE_MANIFEST,
        "purpose": "source_supervised_preprocessing_candidates",
        "split": SPLIT, "intended_split": "train", "fixed_decisions": batch.COUNT,
        "shape_ijk": list(SHAPE), "native_seed_ijk": list(SEED),
        "plane": "native k=shapeK//2=64; CT[:,:,k].T and mask[:,:,k].T; column=i,row=j",
        "point": "project-determined VOI-center voxel; original mask must equal1; never move point or choose another layer",
        "point_authorship": "not an original author-supplied exact click field",
        "normalized_seed_xy": [502, 502], "seed_space": SEED_SPACE,
        "point_quantization": "nearest integer of (pixel_index+0.5)*1000/size, ties upward; inverse floor(q*size/1000) must equal original index",
        "reference": "all original target-mask foreground components on center plane; pixel outer edges max+1; minima floor/maxima ceil to0..1000",
        "question": QUESTION,
        "input": "clean numeric PNG plus common question with explicit task seed only; mask/bbox/source/k are sidecars; no burned point or mask",
        "display": {"numeric_interval": [-500, 1500], "mapping": "floor(clip((scaled+500)/2000,0,1)*255+0.5)",
                    "clinical_HU_calibration_verified": False, "intensity_offset_correction": False},
        "isolation": "parent official-test/bone_00002/native-volume gates retained; actual v8 exclusion independently rerun on these new PNGs",
        "task": "given-point conditional localization, not unprompted lesion detection or clinical diagnosis",
        "parent_comparison": "new native center plane and explicit point both differ from old maximum-area task; not a one-variable paired model score",
        "generalization": "all accepted task points502,502; does not establish arbitrary-point generalization; same source groups, not new patients",
        "training_eligible": False, "production_eligible": False, "qualified_training_rows": 0,
        "clinical_truth_verified": False, "visual_answerability_independently_verified": False,
        "model_calls": 0, "network_requests": 0, "training_started": False,
        "numpy_version": np.__version__, "pillow_version": trial.PILLOW_VERSION,
    }


def _point_xy(indices, dimensions):
    """Quantize pixel centers, refusing indices that cannot roundtrip exactly."""
    _require(len(indices) == len(dimensions) == 2, "Point requires two image axes")
    normalized, inverse = [], []
    for index, size in zip(indices, dimensions, strict=True):
        _require(type(index) is int and type(size) is int and size > 0 and 0 <= index < size,
                 "Seed point is outside image bounds")
        value = ((2 * index + 1) * 1000 + size) // (2 * size)
        recovered = value * size // 1000
        _require(0 <= value <= 1000 and recovered == index, "Seed point quantization does not roundtrip")
        normalized.append(value); inverse.append(recovered)
    return normalized, inverse


def _read_pair(source, pair):
    ct, ch = trial._load_nifti(trial._file(source, pair["ct_path"]))
    mask, mh = trial._load_nifti(trial._file(source, pair["mask_path"]))
    _require(ct.shape == mask.shape and all(ch[k] == mh[k] for k in ("qform_code", "sform_code", "spatial_units_code"))
             and np.allclose(ch["affine_RAS_native"], mh["affine_RAS_native"],
                             atol=trial.NATIVE_TOLERANCE, rtol=0), "CT/mask native grid differs")
    _require(np.isin(mask, [0., 1.]).all(), "Original source mask is not binary")
    return ct, mask, ch


def _plane(ct, mask):
    """Use the fixed original-center plane, never maximum-mask-area selection."""
    _require(ct.shape == mask.shape == SHAPE, "Fixed center recipe requires native shape256x256x128")
    _require(all(type(v) is int and 0 <= v < n for v, n in zip(SEED, SHAPE, strict=True)),
             "Native seed is outside original volume")
    _require(SEED == tuple(n // 2 for n in SHAPE), "Seed is not the frozen native VOI center")
    i, j, k = SEED
    _require(mask[i, j, k] == 1, "Fixed original source seed is not foreground; no point/layer replacement")
    plane, target = ct[:, :, k].T, mask[:, :, k].T
    _require(np.isfinite(plane).all() and np.isin(target, [0., 1.]).all(), "Invalid center-plane pixels/mask")
    target = target.astype(np.uint8)
    height, width = target.shape
    normalized_seed, inverse = _point_xy([i, j], [width, height])
    _require(normalized_seed == [502, 502] and target[inverse[1], inverse[0]] == 1,
             "Common task point does not roundtrip onto original mask")
    xs, ys = np.flatnonzero(target.any(axis=0)), np.flatnonzero(target.any(axis=1))
    pixel = [int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1]
    normalized = [(v * 1000 // n if axis < 2 else (v * 1000 + n - 1) // n)
                  for axis, (v, n) in enumerate(zip(pixel, [width, height, width, height], strict=True))]
    pixels = np.floor(np.clip((plane + 500.) / 2000., 0, 1) * 255. + .5).astype(np.uint8)
    seed = {"native_voxel_index": list(SEED), "pixel_index_xy": [i, j], "pixel_center_xy": [i + .5, j + .5],
            "normalized_xy": normalized_seed, "normalized_roundtrip_pixel_xy": inverse,
            "source_mask_foreground_verified": True,
            "selection": "project_deterministic_VOI_center_not_original_exact_click_field"}
    foreground = plane[target.astype(bool)]
    display = {"source_numeric_interval": [-500, 1500], "width": width, "height": height,
               "selected_numeric_range": [float(plane.min()), float(plane.max())],
               "whole_fraction_below_interval": float(np.mean(plane < -500)),
               "whole_fraction_above_interval": float(np.mean(plane > 1500)),
               "target_fraction_below_interval": float(np.mean(foreground < -500)),
               "target_fraction_above_interval": float(np.mean(foreground > 1500)),
               "target_fraction_inside_interval": float(np.mean((foreground >= -500) & (foreground <= 1500))),
               "crop": False, "flip": False, "rotation": False, "interpolation": False,
               "mask_overlay": False, "point_overlay": False, "clinical_HU_calibration_verified": False}
    return trial._png(pixels), trial._png(target), {
        "source_k_index": k, "source_layer_selection": "fixed_native_center_not_maximum_mask_area",
        "pixel_bbox": pixel, "normalized_bbox": normalized, "segmented_pixels": int(target.sum()),
        "mask_pixels_sha256": trial._sha(target.tobytes()), "seed": seed, "seed_space": SEED_SPACE,
        "display_receipt": display, "all_components_retained": True,
    }


def _read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _derive(acquisition, candidates, official_split, benchmark, parent_package):
    frozen = contract()
    _, pins, roots = q._inputs(acquisition, candidates, official_split, benchmark, parent_package)
    source, parent, candidate_path, split_path, benchmark_path, _ = roots
    parents = _read_rows(parent / "accepted.jsonl")
    decisions = _read_rows(parent / "decisions.jsonl")
    _require(len(decisions) == batch.COUNT and [r["candidate_rank"] for r in decisions] == list(range(1, batch.COUNT + 1)),
             "Parent must retain every frozen original decision in rank order")
    pairs = trial._json(source / ("resolved-pairs.json" if (source / "resolved-pairs.json").exists() else "pairs.json"))["pairs"]
    pair_map = {r["source_lesion_id"]: r for r in pairs}
    parent_map = {r["id"]: r for r in parents}
    prepared = {}
    for decision in decisions:
        decision["parent_status"] = decision["status"]
        decision["conditioning_required"] = True
        if decision["id"] not in parent_map:
            _require(decision["reasons"], "Excluded parent lacks a quarantine reason")
            continue
        _require(not decision["reasons"], "Parent accepted/quarantine decisions conflict")
        parent_row = parent_map[decision["id"]]
        pair = pair_map[parent_row["reference"]["source_lesion_id"]]
        try:
            _require(pair["status"] == batch.ACQUIRED, "Original source pair unavailable")
            ct, mask, header = _read_pair(source, pair)
            png, mpng, reference = _plane(ct, mask)
            # Provenance and unknown physical units survive from the verified parent.
            merged = deepcopy(parent_row["reference"])
            merged.update(reference)
            merged["geometry"] = {
                "shape_ijk": list(ct.shape), "affine_RAS_native": header["affine_RAS_native"],
                "xyzt_units_raw": header["xyzt_units_raw"], "spacing_native": header["spacing_native"],
                "spacing_mm": None, "native_voxel_pairing_verified": True, "metric_geometry_verified": False,
            }
            prepared[decision["id"]] = (png, mpng, merged)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            decision["reasons"].append("seeded_source_validation:" + str(exc))
    with tempfile.TemporaryDirectory(prefix="uls-seeded-v8-exclusion-") as directory:
        scratch = Path(directory); records = []
        for decision in decisions:
            if decision["reasons"]:
                continue
            png = prepared[decision["id"]][0]
            path = scratch / (decision["id"] + ".png"); path.write_bytes(png)
            records.append(batch.EvidenceRecord(
                id=decision["id"], source="ULS23-v1.0.1-bone", source_id=decision["source_lesion_id"],
                url="https://zenodo.org/records/10035161", license="CC BY-NC-SA4.0",
                evidence="Original source mask and project-derived verified target point; not independent medical truth",
                images=[batch.ImageRef(path=str(path), sha256=trial._sha(png))],
                group_id=decision["source_filename_prefix"]))
        kept, issues = batch.quality.exclude_benchmark_groups(records, trial._json(benchmark_path))
        kept_ids = {r.id for r in kept}
        for decision in decisions:
            if not decision["reasons"] and decision["id"] not in kept_ids:
                decision["reasons"].append("seeded_center_PNG_benchmark_connected_group")
    artifacts, accepted = {}, []
    for decision in decisions:
        decision["status"] = "quarantined" if decision["reasons"] else "engineering_candidate"
        if decision["reasons"]:
            continue
        png, mpng, reference = prepared[decision["id"]]
        image_name, mask_name = (folder + "/" + decision["id"] + ".png" for folder in ("images", "reference_masks"))
        artifacts[image_name] = png; artifacts[mask_name] = mpng
        reference.update(reference_mask=mask_name, mask_sha256=trial._sha(mpng))
        accepted.append({
            "id": decision["id"], "split": SPLIT, "intended_split": "train",
            "training_eligible": False, "production_eligible": False, "conditioning_required": True,
            "images": [image_name], "image_sha256": trial._sha(png),
            "qa": {"question": QUESTION, "answer": json.dumps(reference["normalized_bbox"], separators=(",", ":"))},
            "reference": reference, "supervision": "original_source_mask_with_project_verified_point",
            "engineering_checks_passed": True, "source_use_eligibility": "undetermined",
            "medical_truth_verified": False, "visual_answerability_independently_verified": False,
        })
    trl = [{"prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTION}]}],
            "completion": [{"role": "assistant", "content": [{"type": "text", "text": row["qa"]["answer"]}]}],
            "images": row["images"]} for row in accepted]
    factory = [{"conversations": [{"from": "human", "value": "<image>" + QUESTION},
                {"from": "gpt", "value": row["qa"]["answer"]}], "images": row["images"]} for row in accepted]
    license_raw = trial._file(parent, "source-license.txt").read_bytes()
    report = {
        "version": VERSION, "purpose": "source_supervised_preprocessing_candidates",
        "status": "complete" if len(accepted) == batch.COUNT else "partial",
        "accepted": len(accepted), "rejected": batch.COUNT - len(accepted), "decisions": batch.COUNT,
        "requested_prefixes": batch.COUNT, "parent_accepted": len(parents),
        "source_manifest_sha256": q.SOURCE_MANIFEST, "parent_package_manifest_sha256": q.PACKAGE_MANIFEST,
        "source_inventory": trial._inventory(pins["source_files"]),
        "parent_package_inventory": trial._inventory(pins["package_files"]),
        "metadata_sha256": {name: batch._hash(path) for name, path in
                            (("candidates", candidate_path), ("official_split", split_path), ("benchmark", benchmark_path))},
        "source_prefix_count": len({r["source_filename_prefix"] for r in decisions}),
        "reliable_patient_count": None, "clinical_exam_count": None,
        "same_source_groups_as_parent": True, "new_source_groups": 0,
        "rejection_reasons": dict(sorted(Counter(reason for row in decisions for reason in row["reasons"]).items())),
        "conditioning_required": True, "fixed_native_seed_ijk": list(SEED), "fixed_normalized_seed_xy": [502, 502],
        "source_seed_field_authorship": "project_deterministic_center_verified_against_mask_not_author_exact_click",
        "native_center_plane_not_maximum_area": True, "all_selected_mask_components_retained": True,
        "new_PNG_benchmark_gate_executed": True, "benchmark_PNG_exclusion_issues": issues,
        "parent_official_test_development_native_duplicate_gates_reverified": True,
        "paired_single_variable_model_comparison": False, "arbitrary_point_generalization_verified": False,
        "blind_scan_detection_verified": False, "clinical_truth_verified": False,
        "visual_answerability_independently_verified": False, "clinical_HU_calibration_verified": False,
        "source_license": "CC BY-NC-SA4.0", "source_use_eligibility": "undetermined",
        "training_eligible": False, "production_eligible": False, "qualified_training_rows": 0,
        "model_calls": 0, "network_requests": 0, "training_started": False,
    }
    for name, rows in (("accepted.jsonl", accepted), ("decisions.jsonl", decisions),
                       ("rejected.jsonl", [row for row in decisions if row["reasons"]]),
                       ("trl/candidates.jsonl", trl), ("llamafactory/candidates.jsonl", factory)):
        artifacts[name] = trial._lines(rows)
    artifacts.update({"contract.json": trial._encoded(frozen), "batch.json": trial._encoded(report),
                      "source-license.txt": license_raw})
    q._unchanged(pins, roots, frozen["parent_verification_contract"])
    _require(contract() == frozen, "Seeded implementation changed during derivation")
    return report, artifacts


def _output(acquisition, candidates, official_split, benchmark, parent_package, output):
    output = batch._paths(acquisition, candidates, official_split, benchmark, output)
    parent = trial._root(parent_package)
    _require(not output.is_relative_to(parent) and not parent.is_relative_to(output), "Output overlaps parent candidates")
    return output


def _manifest(report, artifacts):
    files = {name: {"bytes": len(raw), "sha256": trial._sha(raw)} for name, raw in sorted(artifacts.items())}
    return {"version": VERSION, "purpose": "source_supervised_preprocessing_candidates", "split": SPLIT,
            "intended_split": "train", "contract": contract(), "files": files,
            "fullset_sha256": trial._sha(trial._encoded(files)),
            "source_manifest_sha256": report["source_manifest_sha256"],
            "parent_package_manifest_sha256": report["parent_package_manifest_sha256"],
            "qualified_training_rows": 0, "training_eligible": False, "production_eligible": False}


def build_seeded(acquisition, candidates, official_split, benchmark, parent_package, output):
    """Publish a new candidate-only point-conditioned package without inference."""
    output = _output(acquisition, candidates, official_split, benchmark, parent_package, output)
    _require(not output.exists(), "Output must be a new nonsymlink directory; overwrite forbidden")
    report, artifacts = _derive(acquisition, candidates, official_split, benchmark, parent_package)
    output.parent.mkdir(parents=True, exist_ok=True); trial._path(output)
    stage = Path(tempfile.mkdtemp(prefix=".uls-voi-seeded-", dir=output.parent))
    try:
        for name, raw in artifacts.items():
            path = stage / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(raw)
        (stage / "manifest.json").write_bytes(trial._encoded(_manifest(report, artifacts)))
        trial._path(output); trial._publish(stage, output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return report


def verify_seeded(acquisition, candidates, official_split, benchmark, parent_package, package):
    """Authenticate parent inputs and rederive every point, pixel, frame and answer."""
    package = trial._root(_output(acquisition, candidates, official_split, benchmark, parent_package, package))
    before = trial._snapshot(package)
    raw = trial._file(package, "manifest.json").read_bytes()
    manifest = trial._json(package / "manifest.json")
    report, expected = _derive(acquisition, candidates, official_split, benchmark, parent_package)
    _require(raw == trial._encoded(_manifest(report, expected)), "Seeded manifest contract/input lineage differs")
    _require(trial._inventory(before) == manifest["files"] | {"manifest.json": {"bytes": len(raw), "sha256": trial._sha(raw)}},
             "Seeded exact file inventory differs")
    for name, data in expected.items():
        _require(trial._file(package, name).read_bytes() == data, "Source-seeded replay differs: " + name)
    _require(trial._snapshot(package) == before, "Seeded package changed during verification")
    return {"version": VERSION, "status": "passed", "batch_status": report["status"],
            "accepted": report["accepted"], "rejected": report["rejected"], "decisions": batch.COUNT,
            "package_manifest_sha256": trial._sha(raw), "source_manifest_sha256": q.SOURCE_MANIFEST,
            "parent_package_manifest_sha256": q.PACKAGE_MANIFEST,
            "source_unchanged": True, "parent_package_unchanged": True, "package_unchanged": True,
            "conditioning_required": True, "new_PNG_benchmark_gate_executed": True,
            "training_eligible": False, "production_eligible": False, "qualified_training_rows": 0,
            "model_calls": 0, "network_requests": 0, "training_started": False}
