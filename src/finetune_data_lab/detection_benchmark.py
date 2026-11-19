"""Read-only detection view of the frozen, evaluation-only GRAZ references.

All available references are source-positive pediatric wrist bonelesions. This
adapter creates no clinical negatives, images, annotations or training samples.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

from . import localization_benchmark

VERSION = "graz-source-detection-benchmark-1"
PARENT_VERSION = "graz-source-localization-benchmark-1"
TARGET_SCOPE = "GRAZ source-defined pediatric wrist bonelesion; source-positive existence and conditional localization"
SPLITS = ("calibration", "holdout")


def contract() -> dict:
    return {
        "version": VERSION, "parent_version": PARENT_VERSION, "purpose": "evaluation_only",
        "declared_schema": 7, "supervision_mode": "source_detection", "target_scope": TARGET_SCOPE,
        "reference_state_counts": {"present": 11, "absent": 0, "unresolved": 0},
        "reference_states_by_split": {"calibration": {"present": 3, "absent": 0, "unresolved": 0},
                                      "holdout": {"present": 8, "absent": 0, "unresolved": 0}},
        "fixed_parent_scope": {"source_patients": 12, "all_rows_by_split": {"calibration": 4, "holdout": 8},
            "eligible_by_split": {"calibration": 3, "holdout": 8},
            "excluded_calibration_rows": 1, "exclusion": "multiple_bonelesion_objects; no union, replacement or negative label"},
        "reference_basis": "verified original single bonelesion polygon and source-defined positive class; inherited vertex-extrema bbox",
        "geometry": "unchanged parent continuous xyxy; no rasterization or plus-one; minima floor and maxima ceil on 0..1000 grid",
        "identity_policy": "retain source-scoped patient/study identity, original PNG16 identity, display identity and frozen split",
        "parent_binding": "each reference and new execution protocol bind the original localization parent manifest SHA256",
        "model_input_policy": "only unchanged display image and one common task instruction; IDs, source/patient fields, original images, polygons, boxes and evidence are audit/scoring only",
        "analysis_scope": "source-relative positive existence and conditional localization; no task-matched clinical negative references",
        "specificity_established": False, "independent_medical_validation": "not_established",
        "btxrd_medical_accuracy_established": False, "training_samples_created": 0,
        "legacy_model_scores_reused": False,
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "parent_loader_implementation_sha256": hashlib.sha256(Path(localization_benchmark.__file__).read_bytes()).hexdigest(),
    }


def _bound_json(parent: Path, name: str, artifacts: dict):
    raw = localization_benchmark._contained(parent, name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != artifacts.get(name):
        raise ValueError("Detection reference metadata differs from verified parent manifest")
    return localization_benchmark._json_line(raw)


def load_detection_references(parent: Path, split: str = "calibration") -> list[dict]:
    """Load only the selected split after complete immutable-parent rederivation.

    The returned reference dictionaries are scorer sidecars. In particular,
    source_evidence/reference_only and all identity/coordinate fields must never
    be serialized into a model's image-and-question payload.
    """
    if split not in SPLITS:
        raise ValueError("Detection reference split must be calibration or holdout")
    parent = Path(parent).resolve(strict=True)
    manifest_path = localization_benchmark._contained(parent, "manifest.json")
    manifest_raw = manifest_path.read_bytes()
    manifest = localization_benchmark._json_line(manifest_raw)
    # The public loader calls verify_localization_benchmark, which reopens all
    # twelve patients, original archive/CSV/object files and PNG16 display data.
    # Do this once, rather than copying or redundantly verifying the large parent.
    loaded = localization_benchmark.load_localization_references(parent, split)
    artifacts = manifest.get("artifacts", {})
    report = _bound_json(parent, "preparation.json", artifacts)
    reference_raw = localization_benchmark._contained(parent, "references.jsonl").read_bytes()
    if hashlib.sha256(reference_raw).hexdigest() != artifacts.get("references.jsonl"):
        raise ValueError("Detection parent references changed during loading")
    full_rows = [localization_benchmark._json_line(line) for line in reference_raw.splitlines() if line.strip()]
    if (manifest.get("version") != PARENT_VERSION or manifest.get("purpose") != "evaluation_only"
            or report.get("version") != PARENT_VERSION or report.get("purpose") != "evaluation_only"
            or report.get("reference_rows") != 12 or report.get("source_patient_count") != 12
            or report.get("all_rows_by_split") != {"calibration": 4, "holdout": 8}
            or report.get("eligible_rows") != 11
            or report.get("eligible_by_split") != {"calibration": 3, "holdout": 8}
            or report.get("excluded_reasons") != {"multiple_bonelesion_objects": 1}):
        raise ValueError("Detection adapter requires the fixed twelve-patient, 3/8 single-object profile")
    excluded = [row for row in full_rows if row.get("eligible") is False]
    if (len(full_rows) != 12 or len(excluded) != 1 or excluded[0].get("split") != "calibration"
            or excluded[0].get("excluded_reasons") != ["multiple_bonelesion_objects"]
            or len({row["source_patient_id"] for row in full_rows}) != 12
            or len({row["patient_group"] for row in full_rows}) != 12
            or len(loaded) != {"calibration": 3, "holdout": 8}[split]):
        raise ValueError("Detection adapter cannot replace, drop or relabel frozen source patients")
    originals = _bound_json(parent, "source_reference/references.json", artifacts)
    original_by_id = {row["id"]: row for row in originals}
    manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
    result = []
    for old in loaded:
        bbox = old.get("reference_bbox")
        if (not isinstance(bbox, list) or len(bbox) != 4 or any(type(x) is not int or not 0 <= x <= 1000 for x in bbox)
                or bbox[0] >= bbox[2] or bbox[1] >= bbox[3] or old.get("eligible") is not True):
            raise ValueError("Detection present reference requires a fully verified integer bbox")
        original = original_by_id[old["reference_only"]["original_reference_id"]]
        receipt = old["reference_only"]["geometry_receipts"][0]
        evidence = {
            "purpose": "audit_and_scoring_only_never_model_input", "source_class": "bonelesion",
            "basis": "original source-positive class and exactly one verified bonelesion polygon",
            "source_reference_id": original["id"], "parent_reference_id": old["id"],
            "parent_manifest_sha256": manifest_sha,
            "source_annotation_sha256": old["reference_only"]["source_annotation_sha256"],
            "source_polygon_sha256": receipt["source_polygon_sha256"],
            "original_image": copy.deepcopy(original["original_image"]),
            "display_image_sha256": old["image_sha256"], "independent_medical_truth_established": False,
        }
        reference = copy.deepcopy(old)
        reference.update(id="graz-source-detection-1-" + old["id"], parent_reference_id=old["id"],
            parent_manifest_sha256=manifest_sha, reference_state="present", target_scope=TARGET_SCOPE,
            image_name=original["image_name"], original_image=copy.deepcopy(original["original_image"]),
            source_evidence=evidence)
        result.append(reference)
    if manifest_path.read_bytes() != manifest_raw:
        raise ValueError("Detection parent manifest changed during loading")
    return result
