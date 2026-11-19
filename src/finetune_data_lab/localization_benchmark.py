"""Portable, evaluation-only localization references from original GRAZ polygons.

This is a new task contract. The older category-visibility scores and labels
never become localization scores or evidence of BTXRD medical correctness.
"""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from typing import Any

from PIL import Image

from . import localization_geometry
from .fracatlas_benchmark import _publish
from .grayscale16 import DISPLAY_VERSION
from .graz_benchmark import verify_graz_preparation
from .localization_geometry import GeometryRejection, normalize_bbox, roundtrip_checks, validate_polygon


VERSION = "graz-source-localization-benchmark-1"
PARENT_VERSION = "graz-bonelesion-source-reference-1"
SPLITS = ("calibration", "holdout")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return _sha(_canonical(value))


def _json(path: Path) -> Any:
    def reject_constant(value: str) -> None:
        raise ValueError("Nonfinite localization benchmark JSON")

    def unique(pairs: list[tuple]) -> dict:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate localization benchmark JSON field")
            result[key] = value
        return result

    return json.loads(path.read_bytes(), parse_constant=reject_constant, object_pairs_hook=unique)


def _contained(root: Path, relative: str) -> Path:
    if (not isinstance(relative, str) or not relative or "\\" in relative
            or PurePosixPath(relative).is_absolute() or any(p in ("", ".", "..") for p in relative.split("/"))):
        raise ValueError("Unsafe localization reference path")
    target = root / relative
    current = target
    while current != root:
        if current.is_symlink():
            raise ValueError("Localization reference symlinks are unsupported")
        current = current.parent
    if not target.is_file() or not target.resolve().is_relative_to(root):
        raise ValueError("Missing contained localization reference file")
    return target


def _inventory(root: Path, *, omit_manifest: bool = False) -> dict[str, str]:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Localization benchmark trees must not contain symlinks")
        if path.is_file() and not (omit_manifest and path == root / "manifest.json"):
            result[path.relative_to(root).as_posix()] = _sha(path.read_bytes())
        elif not path.is_file() and not path.is_dir():
            raise ValueError("Unsupported localization benchmark filesystem entry")
    return result


def _contract() -> dict:
    return {
        "version": VERSION,
        "parent_version": PARENT_VERSION,
        "purpose": "evaluation_only",
        "population_and_scope": "source-relative pediatric wrist bonelesion localization",
        "target": "one original bonelesion polygon; multiple objects excluded without union or replacement",
        "reference_bbox_definition": "continuous top-left xyxy polygon vertex extrema; no rasterization and no plus-one",
        "normalization": "integer 0..1000; floor minimum edges and ceil maximum edges",
        "display_version": DISPLAY_VERSION,
        "display_transform": "parent fixed full-range PNG16 display; original image dimensions and coordinates unchanged",
        "split_policy": "inherit all 12 original fixed source patients and calibration/holdout assignments",
        "source_identity": "source-scoped patient_id; examination key is patient_id plus study_number",
        "quality_scope": "source annotation and engineering consistency; no independent medical truth",
        "btxrd_medical_correctness_established": False,
        "clinical_specificity_established": False,
        "legacy_visibility_scores_reused": False,
        "implementation_sha256": _sha(Path(__file__).read_bytes()),
        "geometry_implementation_sha256": _sha(Path(localization_geometry.__file__).read_bytes()),
    }


def _derive(parent: Path) -> tuple[list[dict], dict, dict]:
    # This reopens original archive members, source CSV, PNG16 and the original
    # object files. Rehashing derived reference JSON cannot replace that evidence.
    parent_report = verify_graz_preparation(parent)
    if parent_report.get("version") != PARENT_VERSION:
        raise ValueError("Unsupported parent reference version")
    parent_refs = _json(_contained(parent, "references.json"))
    if not isinstance(parent_refs, list) or len(parent_refs) != 12:
        raise ValueError("Localization benchmark must preserve twelve original source patients")
    references = []
    seen_patients, seen_indices, seen_ids = set(), set(), set()
    for original in parent_refs:
        index = original.get("selection_index")
        patient, study = original.get("patient_id"), original.get("study_number")
        if (type(index) is not int or not 0 <= index < 12 or index in seen_indices
                or not isinstance(patient, str) or not re.fullmatch(r"[0-9]+", patient)
                or not isinstance(study, str) or not re.fullmatch(r"[0-9]+", study)
                or patient in seen_patients):
            raise ValueError("Invalid frozen source-patient selection")
        split = "calibration" if index < 4 else "holdout"
        group = f"graz:14825193:v2:patient:{patient}"
        if (original.get("split") != split or original.get("patient_group") != group
                or original["source_csv_row"].get("patient_id") != patient
                or original["source_csv_row"].get("study_number") != study):
            raise ValueError("Localization cannot change source-patient or examination assignment")
        seen_patients.add(patient)
        seen_indices.add(index)
        reference_id = "graz-localization-1-" + original["id"]
        if reference_id in seen_ids:
            raise ValueError("Duplicate localization reference identity")
        seen_ids.add(reference_id)
        image_name = original["image_name"]
        image_relative = "images/" + image_name
        errors = list(original.get("excluded_reasons", []))
        width = height = image_sha = None
        annotation_sha = None
        annotation_relative = original.get("original_annotation_path")
        polygon_objects, object_indices, geometries = [], [], []
        if original.get("display_receipt") is not None:
            image_path = _contained(parent, image_relative)
            image_sha = _sha(image_path.read_bytes())
            with Image.open(image_path) as display:
                display.load()
                width, height = display.size
                if display.format != "PNG" or display.getexif().get(274) not in (None, 1):
                    raise ValueError("Localization display must preserve the original coordinate orientation")
            if (image_sha != original["display_receipt"]["display"]["sha256"]
                    or width != original["original_image"]["width"] or height != original["original_image"]["height"]
                    or original["display_receipt"].get("image_coordinates_preserved") is not True):
                raise ValueError("Localization parent display changed dimensions or pixels")
        else:
            errors.append("original_display_unavailable")
        if annotation_relative is not None:
            annotation_path = _contained(parent, annotation_relative)
            annotation_raw = annotation_path.read_bytes()
            annotation_sha = _sha(annotation_raw)
            if annotation_sha != original["source_record"]["annotation"]["sha256"]:
                raise ValueError("Original localization annotation identity mismatch")
            annotation = _json(annotation_path)
            if _digest(annotation) != _digest(original["original_annotation"]):
                raise ValueError("Original localization annotation values differ")
            if width is not None and (
                type(annotation["size"].get("width")) is not int or type(annotation["size"].get("height")) is not int
                or annotation["size"] != {"width": width, "height": height}
            ):
                raise ValueError("Original polygon/display dimensions differ")
            for object_index, obj in enumerate(annotation["objects"]):
                if obj.get("classTitle") != "bonelesion":
                    continue
                polygon_objects.append(copy.deepcopy(obj))
                object_indices.append(object_index)
                if width is None:
                    continue
                try:
                    points = validate_polygon(obj["points"]["exterior"], width, height)
                    # The parent raw object convention is strictly within W,H.
                    if any(x >= width or y >= height for x, y in points):
                        raise GeometryRejection("source_polygon_outside_parent_pixel_domain")
                    box = [min(p[0] for p in points), min(p[1] for p in points),
                           max(p[0] for p in points), max(p[1] for p in points)]
                    normalized = normalize_bbox(box, width, height)
                    geometries.append({"source_object_index": object_index, "source_pixel_bbox": box,
                        "reference_bbox": normalized, "source_polygon_sha256": _digest(obj["points"]["exterior"]),
                        "roundtrip_checks": roundtrip_checks(box, normalized, width, height)})
                except GeometryRejection as error:
                    errors.append("invalid_original_polygon:" + error.code)
            if _digest(polygon_objects) != _digest(original["bonelesion_objects"]):
                raise ValueError("Localization object values differ from original source objects")
        else:
            errors.append("original_annotation_unavailable")
        if len(polygon_objects) != 1:
            errors.append("multiple_bonelesion_objects" if len(polygon_objects) > 1 else "no_bonelesion_polygon")
        errors = sorted(set(errors))
        eligible = not errors
        if eligible and len(geometries) != 1:
            raise ValueError("Eligible localization reference lacks one fully checked geometry")
        reference = {
            "id": reference_id, "source_id": original["source_id"], "patient_group": group,
            "source_patient_id": patient, "study_number": study, "split": split,
            "image": "source_reference/" + image_relative, "image_sha256": image_sha,
            "width": width, "height": height, "eligible": eligible, "excluded_reasons": errors,
            "reference_bbox": geometries[0]["reference_bbox"] if eligible else None,
            "source_pixel_bbox": geometries[0]["source_pixel_bbox"] if eligible else None,
            "reference_only": {"purpose": "audit_and_scoring_only_never_model_input",
                "original_reference_id": original["id"], "selection_index": index,
                "source_annotation": "source_reference/" + annotation_relative if annotation_relative else None,
                "source_annotation_sha256": annotation_sha, "source_bonelesion_object_indices": object_indices,
                "original_bonelesion_objects": polygon_objects, "geometry_receipts": geometries,
                "source_reference_semantics": "derived polygon bbox; not independent medical lesion truth"},
        }
        references.append(reference)
    references.sort(key=lambda r: r["reference_only"]["selection_index"])
    report = {
        "status": "prepared", "version": VERSION, "purpose": "evaluation_only", "contract": _contract(),
        "validation_mode": "synthetic_fixture" if parent_report.get("provenance", {}).get("status") == "synthetic_fixture" else "verified_source_reference",
        "parent_reference_version": PARENT_VERSION, "reference_rows": len(references),
        "eligible_rows": sum(r["eligible"] for r in references),
        "eligible_by_split": {split: sum(r["eligible"] and r["split"] == split for r in references) for split in SPLITS},
        "all_rows_by_split": {split: sum(r["split"] == split for r in references) for split in SPLITS},
        "source_patient_count": len(seen_patients), "source_examination_count": len({(r["source_patient_id"], r["study_number"]) for r in references}),
        "excluded_reasons": dict(Counter(reason for r in references for reason in r["excluded_reasons"])),
        "references_sha256": _digest(references), "network_requests": 0, "model_calls": 0,
        "legacy_visibility_scores_reused": False, "independent_medical_validation": "not_run",
        "btxrd_medical_accuracy": "not_established", "clinical_specificity": None, "training_utility": "not_evaluated",
    }
    parent_binding = {"parent_reference_identity_sha256": _sha(_contained(parent, "identity_manifest.json").read_bytes()),
                      "parent_preparation_sha256": _sha(_contained(parent, "preparation.json").read_bytes())}
    return references, report, parent_binding


def verify_localization_benchmark(output: Path) -> dict:
    output = Path(output).resolve(strict=True)
    manifest = _json(_contained(output, "manifest.json"))
    if (manifest.get("version") != VERSION or manifest.get("purpose") != "evaluation_only"
            or _digest(manifest.get("contract")) != _digest(_contract())):
        raise ValueError("Localization benchmark version or contract differs")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or "manifest.json" in artifacts:
        raise ValueError("Invalid localization benchmark artifact manifest")
    for relative, checksum in artifacts.items():
        _contained(output, relative)
        if not isinstance(checksum, str) or not re.fullmatch("[a-f0-9]{64}", checksum):
            raise ValueError("Invalid localization benchmark artifact checksum")
    if _inventory(output, omit_manifest=True) != artifacts:
        raise ValueError("Localization benchmark artifact inventory/checksum mismatch")
    references, expected, binding = _derive(output / "source_reference")
    actual = [_json_line(line) for line in _contained(output, "references.jsonl").read_bytes().splitlines() if line.strip()]
    if _digest(actual) != _digest(references) or _digest(_json(_contained(output, "preparation.json"))) != _digest(expected):
        raise ValueError("Localization references require complete original-source rederivation")
    if any(manifest.get(key) != value for key, value in binding.items()):
        raise ValueError("Localization parent source binding differs")
    return {**expected, "valid": True, "manifest_sha256": _sha((output / "manifest.json").read_bytes()), "artifact_count": len(artifacts)}


def _json_line(raw: bytes) -> Any:
    # Roundtrip through the same strict reader semantics without temporary files.
    def reject(value):
        raise ValueError("Nonfinite localization reference JSON")
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate localization reference JSON field")
            result[key] = value
        return result
    return json.loads(raw, parse_constant=reject, object_pairs_hook=unique)


def prepare_localization_benchmark(parent: Path, output: Path) -> dict:
    parent = Path(parent).resolve(strict=True)
    requested = Path(output).absolute()
    if requested.exists() or requested.is_symlink():
        raise FileExistsError("Localization reference output already exists; choose a new version")
    output = requested.resolve()
    if parent.is_relative_to(output) or output.is_relative_to(parent):
        raise ValueError("Localization output must be separate from immutable parent reference")
    references, report, binding = _derive(parent)
    before = _inventory(parent)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".localization-reference-", dir=output.parent))
    try:
        shutil.copytree(parent, stage / "source_reference")
        if _inventory(stage / "source_reference") != before:
            raise ValueError("Parent localization reference changed during copy")
        (stage / "references.jsonl").write_bytes(b"".join(_canonical(r) + b"\n" for r in references))
        (stage / "preparation.json").write_bytes(_canonical(report) + b"\n")
        (stage / "README.md").write_text(
            "# GRAZ source-relative localization reference\n\n"
            "Evaluation only. The original twelve source patients and splits are retained. "
            "Only single bonelesion polygons yield references; multiple objects are excluded without union or replacement. "
            "Boxes are derived vertex extrema, with no rasterization or plus-one; normalized minima use floor and maxima ceil. "
            "Fixed source PNG16 display preserves dimensions and coordinates. Raw polygons and coordinates are scoring-only sidecars. "
            "Source-relative localization does not establish BTXRD medical accuracy, clinical specificity or training utility. "
            "No older visibility scores are reused.\n", encoding="utf-8")
        manifest = {"version": VERSION, "purpose": "evaluation_only", "contract": _contract(), **binding,
                    "artifacts": _inventory(stage)}
        (stage / "manifest.json").write_bytes(_canonical(manifest) + b"\n")
        verify_localization_benchmark(stage)
        if _inventory(parent) != before:
            raise ValueError("Immutable parent reference changed during preparation")
        _publish(stage, output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return verify_localization_benchmark(output)


def load_localization_references(output: Path, split: str = "calibration") -> list[dict]:
    if split not in SPLITS:
        raise ValueError("Localization reference split must be calibration or holdout")
    output = Path(output).resolve(strict=True)
    verify_localization_benchmark(output)
    refs = [_json_line(line) for line in (output / "references.jsonl").read_bytes().splitlines() if line.strip()]
    return [{**r, "image": str(_contained(output, r["image"]))} for r in refs if r["eligible"] and r["split"] == split]
