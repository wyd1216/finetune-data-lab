"""Acquire a fixed patient reserve as source-positive evidence, never SFT.

The new reserve has no negative labels and is not a clinical test set. Source
polygons and fixed displays can support later, separately registered evaluation.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import hashlib
import json
from pathlib import Path
import shutil

from . import graz_patient_reserve, graz_range, grayscale16, localization_geometry
from .graz_benchmark import _polygons, _production
from .storage import RunLock, digest, read_json, write_json

VERSION = "graz-patient-positive-reserve-1"
LIMITS = {"max_requests": 80, "max_bytes": 60_000_000}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _jsonl(rows):
    return b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode() for row in rows)


def contract():
    return {"version": VERSION, "purpose": "evaluation_only", "limits": LIMITS,
        "selection": "all seventeen frozen candidates; no replacement, all source-patient CSV images reserved",
        "target": "source bonelesion, one valid original polygon; not histology or clinical diagnosis",
        "negative_references": 0, "model_calls": 0, "training_started": False,
        "partition": "evaluation_reserve", "unexposed_full_pipeline_claim": False,
        "display": grayscale16.DISPLAY_RULE,
        "implementation_sha256": {module.__name__: _sha(Path(module.__file__).read_bytes())
            for module in (graz_patient_reserve, graz_range, grayscale16, localization_geometry)},
        "collector_sha256": _sha(Path(__file__).read_bytes())}


def _file(root, relative):
    if (not isinstance(relative, str) or not relative or "\\" in relative
            or Path(relative).is_absolute() or any(x in ("", ".", "..") for x in relative.split("/"))):
        raise ValueError("Unsafe reserve artifact path")
    path = root / relative
    if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Missing contained reserve artifact")
    current = path
    while current != root:
        if current.is_symlink():
            raise ValueError("Reserve artifact symlinks are unsupported")
        current = current.parent
    return path


def _inventory(root):
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Reserve trees cannot contain symlinks")
        if path.is_file() and path != root / "manifest.json":
            result[path.relative_to(root).as_posix()] = {"sha256": _sha(path.read_bytes()), "bytes": path.stat().st_size}
    return result


def _commit(path, value):
    if path.exists():
        if path.is_symlink() or path.read_bytes() != value:
            raise ValueError("Refusing to repair or overwrite an existing reserve artifact")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(value)


def derive_positive_reference(selected, image_raw, annotation_raw):
    """Validate raw pairing and derive a single source-polygon bounding box."""
    display, receipt = grayscale16.render_png16(image_raw)
    annotation = json.loads(annotation_raw)
    width, height = receipt["original"]["width"], receipt["original"]["height"]
    objects = _polygons(annotation, width, height)
    row = {"id": "graz-reserve-" + selected["filestem"], "filestem": selected["filestem"],
        "patient_id": selected["patient_id"], "patient_group": selected["patient_group"],
        "study_number": selected["study_number"], "partition": "evaluation_reserve",
        "source_csv_row": selected["source_csv_row"], "purpose": "evaluation_only",
        "raw_image": "raw/images/" + selected["filestem"] + ".png",
        "raw_annotation": "raw/annotations/" + selected["filestem"] + ".json",
        "display_image": "images/" + selected["filestem"] + ".png",
        "annotation_sha256": _sha(annotation_raw), "display_receipt": receipt,
        "source_bonelesion_objects": copy.deepcopy(objects), "source_bonelesion_object_count": len(objects),
        "prior_annotation_probe": selected["prior_annotation_probe"], "excluded_reasons": [],
        "reference_state": None, "reference_bbox": None,
        "medical_truth_verified": False, "model_evaluated": False}
    if len(objects) != 1:
        row["excluded_reasons"].append("requires_exactly_one_original_bonelesion_polygon")
    else:
        try:
            points = localization_geometry.validate_polygon(objects[0]["points"]["exterior"], width, height)
            box = [min(p[0] for p in points), min(p[1] for p in points),
                   max(p[0] for p in points), max(p[1] for p in points)]
            normalized = localization_geometry.normalize_bbox(box, width, height)
            row.update(source_pixel_bbox=box, candidate_source_bbox=normalized,
                roundtrip_checks=localization_geometry.roundtrip_checks(box, normalized, width, height))
        except localization_geometry.GeometryRejection as exc:
            row["excluded_reasons"].append("invalid_original_polygon:" + exc.code)
    return row, display


def finalize_references(rows, production_raw):
    """Quarantine connected source patients on known overlap or duplicates."""
    _, _, known_bytes, known_pixels = _production(production_raw, synthetic_fixture=False)
    result = copy.deepcopy(rows)
    blocked = defaultdict(set)
    identities = defaultdict(list)
    for row in result:
        receipt = row["display_receipt"]
        original, display = receipt["original"], receipt["display"]
        if (original["sha256"] in known_bytes or display["sha256"] in known_bytes
                or display["pixel_sha256"] in known_pixels):
            blocked[row["patient_group"]].add("patient_has_known_training_or_existing_reference_overlap")
        for key, value in (("raw", original["sha256"]), ("native", original["native_pixel_sha256"]),
                           ("display", display["pixel_sha256"])):
            identities[(key, value)].append(row)
    for members in identities.values():
        if len(members) > 1:
            for row in members:
                blocked[row["patient_group"]].add("patient_has_duplicate_acquired_image_identity")
    for row in result:
        row["excluded_reasons"] = sorted(set(row["excluded_reasons"]) | blocked[row["patient_group"]])
        row["reference_eligible"] = not row["excluded_reasons"]
        if row["reference_eligible"]:
            row.update(reference_state="present", reference_bbox=row["candidate_source_bbox"])
    return result


def _summary(rows, reservation, root):
    eligible = [row for row in rows if row["reference_eligible"]]
    return {"version": VERSION, "purpose": "evaluation_only", "status": "source_positive_reserve_prepared",
        "selected_images": len(rows), "acquired_images": len(rows),
        "acquired_source_patients": len({r["patient_group"] for r in rows}),
        "eligible_single_polygon_references": len(eligible),
        "eligible_source_patients": len({r["patient_group"] for r in eligible}),
        "candidate_patient_study_keys": len({(r["patient_id"], r["study_number"]) for r in rows}),
        "reserved_patient_scope": reservation,
        "reference_state_counts": {"present": len(eligible), "absent": 0, "unresolved": 0},
        "excluded_reasons": dict(Counter(reason for row in rows for reason in row["excluded_reasons"])),
        "model_calls": 0, "new_sft_rows": 0, "training_started": False,
        "http_ledger_sha256": _sha((root / "network/download-ledger.json").read_bytes()),
        "patient_id_scope": "within pinned GRAZ v2 only", "reliable_clinical_exam_count": None,
        "clinical_positive_negative_test_set_ready": False, "clinical_specificity_available": False,
        "medical_truth_verified": False, "full_pipeline_unexposed": False,
        "production_patient_group_enforcement": "reservation metadata; current global hash union does not enforce patient_groups",
        "limitations": ["Source positive pediatric wrist references only; no source-grounded negatives or malignancy labels",
            "Two source patients had earlier annotation probes; images have not been model evaluated in this phase",
            "All CSV rows of reserved patients remain reserved regardless of acquisition or reference eligibility",
            "No unknown cross-source patient, arbitrary crop/reencoding or model pretraining isolation claim",
            "Partial ZIP member CRC and source-index checks are not whole-archive MD5 validation",
            "Evaluation-only artifact has no training adapters; no SFT or clinical test set is created"]}


def _derive_package(root):
    reservation = graz_patient_reserve.verify_graz_reservation(root / "reservation")
    invocation = read_json(root / "invocation.json")
    if invocation["contract"] != contract():
        raise ValueError("Reserve implementation or configuration changed")
    if (invocation["reservation_manifest_sha256"] != _sha((root / "reservation/manifest.json").read_bytes())
            or invocation["production_identity_sha256"] != _sha((root / "production-identities.json").read_bytes())):
        raise ValueError("Reserve input binding changed")
    selected = read_json(root / "reservation/selection.json")["selected"]
    rows = []
    with graz_range.RangeClient(root / "network", digest(invocation), read_only=True, **LIMITS) as client:
        for chosen in selected:
            stem = chosen["filestem"]
            image = client.get(chosen["image_member"]["archive_file_id"], chosen["image_member"], "image-" + stem)
            annotation = client.get(chosen["annotation_member"]["archive_file_id"], chosen["annotation_member"], "annotation-" + stem)
            if _file(root, "raw/images/" + stem + ".png").read_bytes() != image or _file(root, "raw/annotations/" + stem + ".json").read_bytes() != annotation:
                raise ValueError("Saved raw evidence differs from original cached member")
            row, display = derive_positive_reference(chosen, image, annotation)
            if _file(root, row["display_image"]).read_bytes() != display:
                raise ValueError("Fixed display differs from original PNG16 reconstruction")
            rows.append(row)
    rows = finalize_references(rows, (root / "production-identities.json").read_bytes())
    return rows, _summary(rows, reservation, root)


def verify_positive_reserve(output):
    root = Path(output).resolve(strict=True)
    manifest = read_json(_file(root, "manifest.json"))
    if (manifest.get("version") != VERSION or manifest.get("purpose") != "evaluation_only"
            or manifest.get("reservation_manifest_sha256") != read_json(_file(root, "invocation.json"))["reservation_manifest_sha256"]
            or manifest.get("artifacts") != _inventory(root)):
        raise ValueError("Reserve inventory differs from its frozen manifest")
    rows, summary = _derive_package(root)
    if (_file(root, "references.jsonl").read_bytes() != _jsonl(rows)
            or _file(root, "summary.json").read_bytes() != _encoded(summary)):
        raise ValueError("Reference decisions differ from raw source reconstruction")
    images = [{"sha256": row["display_receipt"]["display"]["sha256"],
        "pixel_sha256": row["display_receipt"]["display"]["pixel_sha256"]} for row in rows]
    identity = {"version": 1, "purpose": "evaluation_only", "dataset": "GRAZ patient positive reserve",
        "images": images, "undecodable_images": [], "raw_images_version": "raw-image-identities-1",
        "raw_images": [{"sha256": r["display_receipt"]["original"]["sha256"]} for r in rows],
        "patient_groups": sorted({r["patient_group"] for r in rows}),
        "patient_groups_are_enforced_by_global_hash_union": False,
        "provenance": {"reservation_manifest_sha256": manifest["reservation_manifest_sha256"],
                       "version": VERSION}}
    if _file(root, "identity_manifest.json").read_bytes() != _encoded(identity):
        raise ValueError("Reference exclusion identities changed")
    return summary | {"valid": True, "manifest_sha256": _sha((root / "manifest.json").read_bytes())}


def acquire_positive_reserve(reservation, production_identities, output, *, resume=False, transport=None):
    reservation, production_identities = Path(reservation).resolve(strict=True), Path(production_identities).resolve(strict=True)
    output = Path(output).absolute()
    if any(p.is_symlink() for p in (output, *output.parents)):
        raise ValueError("Acquisition output path cannot contain symlinks")
    for immutable in (reservation, production_identities.parent):
        if output == immutable or output.is_relative_to(immutable):
            raise ValueError("Acquisition output must be isolated from immutable inputs")
    graz_patient_reserve.verify_graz_reservation(reservation)
    production_raw = production_identities.read_bytes()
    _production(production_raw, synthetic_fixture=False)
    invocation = {"contract": contract(), "reservation_manifest_sha256": _sha((reservation / "manifest.json").read_bytes()),
        "production_identity_sha256": _sha(production_raw)}
    with RunLock(output):
        if (output / "manifest.json").exists():
            if not resume or read_json(output / "invocation.json") != invocation:
                raise ValueError("Completed reserve requires identical inputs and explicit resume")
            return verify_positive_reserve(output)
        path = output / "invocation.json"
        if path.exists():
            if not resume or read_json(path) != invocation:
                raise ValueError("Interrupted reserve requires identical inputs and explicit resume")
        else:
            if resume or any(p.name != ".run.lock" for p in output.iterdir()):
                raise ValueError("New acquisition needs a new empty run directory")
            write_json(path, invocation)
        if not (output / "reservation").exists():
            shutil.copytree(reservation, output / "reservation")
        if graz_patient_reserve.verify_graz_reservation(output / "reservation") != graz_patient_reserve.verify_graz_reservation(reservation):
            raise ValueError("Copied reservation differs from original")
        _commit(output / "production-identities.json", production_raw)
        selected = read_json(output / "reservation/selection.json")["selected"]
        with graz_range.RangeClient(output / "network", digest(invocation), transport=transport, **LIMITS) as client:
            for chosen in selected:
                stem = chosen["filestem"]
                image = client.get(chosen["image_member"]["archive_file_id"], chosen["image_member"], "image-" + stem)
                annotation = client.get(chosen["annotation_member"]["archive_file_id"], chosen["annotation_member"], "annotation-" + stem)
                row, display = derive_positive_reference(chosen, image, annotation)
                _commit(output / row["raw_image"], image)
                _commit(output / row["raw_annotation"], annotation)
                _commit(output / row["display_image"], display)
        rows, summary = _derive_package(output)
        _commit(output / "references.jsonl", _jsonl(rows))
        _commit(output / "summary.json", _encoded(summary))
        identity = {"version": 1, "purpose": "evaluation_only", "dataset": "GRAZ patient positive reserve",
            "images": [{"sha256": r["display_receipt"]["display"]["sha256"],
                        "pixel_sha256": r["display_receipt"]["display"]["pixel_sha256"]} for r in rows],
            "undecodable_images": [], "raw_images_version": "raw-image-identities-1",
            "raw_images": [{"sha256": r["display_receipt"]["original"]["sha256"]} for r in rows],
            "patient_groups": sorted({r["patient_group"] for r in rows}),
            "patient_groups_are_enforced_by_global_hash_union": False,
            "provenance": {"reservation_manifest_sha256": invocation["reservation_manifest_sha256"], "version": VERSION}}
        _commit(output / "identity_manifest.json", _encoded(identity))
        write_json(output / "manifest.json", {"version": VERSION, "purpose": "evaluation_only",
            "reservation_manifest_sha256": invocation["reservation_manifest_sha256"], "artifacts": _inventory(output)})
        return verify_positive_reserve(output)
