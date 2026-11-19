"""Portable GRAZ patient reservations before new evaluation-only acquisition.

This is a metadata freeze, never a clinical reference or a production SFT set.
Original twelve-patient assignments remain unchanged. No image is read here.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import tempfile

from . import graz_benchmark as graz
from .fracatlas_benchmark import _publish

VERSION = "graz-new-patient-evaluation-reservation-1"
SELECTION_SHA256 = "5152fb01876d56aeaeff1246805af439c37b7223bb302f7c65e8e17767cc1f8a"
METADATA_SHA256 = "2032a9bb9983d45ddd819ab6a5d6ba5b7bcfd853ca094e593920bb726c0f48b7"
DIRECTORY_SHA256 = {
    34268828: "ec02e2b122e8e4104ac528f4f5c79bb6802c6f842aede24b57e27b8c27482551",
    34268849: "97d1122c4f215b88c02bbe099e7cee1a3e59bc3674c9037e9f0970e31c818ca2",
    34268864: "1af5752bd13593d2e9306ce8ae3250b5cbb3c165176f335c811a25fc3964d013",
    34268891: "2b41f0ffab86c15808258d8259fb889404790619907d3aa6d410ce2154a4786d",
}
DEVELOPMENT_PROBE_PATIENTS = {"674", "2737"}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _json(raw):
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError("Duplicate reservation JSON field")
            result[key] = value
        return result
    def reject(value):
        raise ValueError("Nonfinite reservation JSON")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=reject)


def _jsonl(rows):
    return b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False) + "\n").encode() for row in rows)


def contract():
    return {"version": VERSION, "purpose": "evaluation_only", "source": "figshare:14825193:v2",
        "policy": "Reserve every nonlegacy patient with a historical-eligible bonelesion candidate, including all original CSV images and study keys; no replacement after acquisition or model outcomes.",
        "partition": "new evaluation reservation only; no calibration/holdout reassignment of historical patients",
        "negative_policy": "No absent or should-abstain truth is derived from missing labels or fracture flags.",
        "identity_scope": "Reliable source-local patient IDs; CSV patient/study keys are not verified clinical examination counts.",
        "implementation_sha256": _sha(Path(__file__).read_bytes()),
        "legacy_selection_implementation_sha256": _sha(Path(graz.__file__).read_bytes())}


def _safe(root, relative):
    path = root / relative
    for current in (path, *path.parents):
        if current == root:
            break
        if current.is_symlink():
            raise ValueError("Reservation inputs must not contain symlinks")
    if not path.is_file() or not path.resolve().is_relative_to(root):
        raise ValueError("Missing contained reservation input")
    if path.stat().st_size > 64_000_000:
        raise ValueError("Reservation metadata exceeds bounded size")
    return path


def _counts(rows):
    return {"images": len(rows), "source_patients": len({r["patient_id"] for r in rows}),
        "source_patient_study_keys": len({(r["patient_id"], r["study_number"]) for r in rows})}


def derive_graz_patient_reserve(source_root: Path, *, synthetic_fixture: bool = False) -> dict[str, bytes]:
    """Rederive the freeze from pinned original bytes, without image or HTTP reads.

    Returned paths include portable ``source/`` evidence and derived records.
    ``synthetic_fixture`` is test-only and is deliberately absent from the CLI.
    """
    root = Path(source_root).resolve(strict=True)
    blobs = {}
    def read(relative):
        if relative not in blobs:
            blobs[relative] = _safe(root, relative).read_bytes()
        return blobs[relative]
    def obj(relative):
        return _json(read(relative))
    for name in graz.SOURCE_NAMES:
        read("metadata/" + name)
    pins = {"metadata/graz-v2-metadata.json": METADATA_SHA256,
        "metadata/graz-dataset.csv": graz.CSV_SHA256,
        "metadata/graz-bonelesion-reference-candidates.jsonl": graz.CANDIDATES_SHA256,
        "metadata/graz-annotation-zip-members.json": graz.ANNOTATION_INDEX_SHA256,
        "selection.json": SELECTION_SHA256}
    if not synthetic_fixture and any(_sha(read(name)) != value for name, value in pins.items()):
        raise ValueError("Pinned original reservation metadata differs")
    metadata = obj("metadata/graz-v2-metadata.json")
    files = {row["id"]: row for row in metadata.get("files", [])}
    if (metadata.get("id") != 14825193 or metadata.get("version") != 2
            or len(metadata.get("files", [])) != len(graz.FILE_PINS) or set(files) != set(graz.FILE_PINS)
            or metadata.get("license", {}).get("url", "").rstrip("/") != "https://creativecommons.org/licenses/by/4.0"):
        raise ValueError("Pinned reservation source version/license differs")
    for fid, (name, size, md5) in graz.FILE_PINS.items():
        if any(files[fid].get(key) != value for key, value in {"name": name, "size": size,
                "computed_md5": md5, "supplied_md5": md5,
                "download_url": f"https://ndownloader.figshare.com/files/{fid}"}.items()):
            raise ValueError("Pinned reservation archive identity differs")
    original_selection = obj("selection.json")
    expected_pins = {name: {"path": "metadata/" + name, "sha256": _sha(read("metadata/" + name)),
        "bytes": len(read("metadata/" + name))} for name in graz.SOURCE_NAMES}
    if original_selection.get("source_pins") != expected_pins:
        raise ValueError("Original reservation source pin coverage differs")
    reader = csv.DictReader(io.StringIO(read("metadata/graz-dataset.csv").decode("utf-8-sig")))
    if tuple(reader.fieldnames or ()) != graz.COLUMNS:
        raise ValueError("Original reservation CSV schema differs")
    csv_rows = list(reader)
    by_stem = {}
    for row in csv_rows:
        stem = row.get("filestem", "")
        match = re.fullmatch(r"([0-9]{4})_([0-9]{10})_([0-9]{2})_WRI-([LR])([123])_([MFO])[0-9]{3}", stem)
        if (set(row) != set(graz.COLUMNS) or any(type(value) is not str for value in row.values())
                or not match or stem in by_stem or not row["patient_id"].isdigit()
                or not row["study_number"].isdigit()
                or [int(match[1]), int(match[2]), int(match[3])] !=
                    [int(row["patient_id"]), int(row["timehash"]), int(row["study_number"])]
                or [match[4], match[5], match[6]] != [row["laterality"], row["projection"], row["gender"]]):
            raise ValueError("Invalid original CSV patient/image identity")
        by_stem[stem] = row
    candidates = [_json(line) for line in read("metadata/graz-bonelesion-reference-candidates.jsonl").splitlines() if line.strip()]
    legacy, legacy_counts = graz._source_selection(candidates, by_stem)
    if (original_selection.get("seed") != 42 or original_selection.get("target_patients") != 12
            or original_selection.get("purpose") != "evaluation_only" or original_selection.get("selected") != legacy
            or any(original_selection.get(key) != value for key, value in legacy_counts.items())):
        raise ValueError("Original twelve-patient selection cannot be changed")
    legacy_by_patient = {row["patient_id"]: row for row in legacy}
    chosen = sorted((row for row in candidates if row["source_csv_row"]["patient_id"] not in legacy_by_patient
        and row["source_csv_row"]["diagnosis_uncertain"] != "1"), key=lambda row: row["filestem"])
    patients = {row["source_csv_row"]["patient_id"] for row in chosen}
    if not chosen or not patients:
        raise ValueError("No new source-positive metadata candidates")
    ledger = obj("download-ledger.json")
    if ledger.get("selection_sha256") != _sha(read("selection.json")):
        raise ValueError("Original range ledger belongs to another selection")
    attempts = {row["request_index"]: row for row in ledger.get("attempts", [])}
    if len(attempts) != len(ledger.get("attempts", [])):
        raise ValueError("Duplicate original range ledger attempt")
    image_members = {}
    directory_ids = [fid for fid in DIRECTORY_SHA256 if (root / f"directories/{fid}.json").exists()]
    if not synthetic_fixture and set(directory_ids) != set(DIRECTORY_SHA256):
        raise ValueError("All original image archive directories are required")
    for fid in directory_ids:
        name = f"directories/{fid}.json"
        directory = obj(name)
        if not synthetic_fixture and _sha(read(name)) != DIRECTORY_SHA256[fid]:
            raise ValueError("Pinned original archive directory differs")
        raw = read(f"ranges/{fid}-central-directory.bin")
        receipt = obj(f"ranges/{fid}-central-directory.bin.receipt.json")
        start, end = receipt.get("range_start"), receipt.get("range_end")
        event = attempts.get(receipt.get("final_request_index"), {})
        if (type(start) is not int or type(end) is not int or not 0 <= start <= end < files[fid]["size"]
                or end - start + 1 != len(raw) or receipt.get("bytes") != len(raw)
                or receipt.get("archive_file_id") != fid or receipt.get("archive_name") != files[fid]["name"]
                or receipt.get("sha256") != _sha(raw) or receipt.get("whole_archive_md5_verified") is not False
                or event.get("status") != "complete" or event.get("http_status") != 206
                or event.get("range_start") != start or event.get("range_end") != end
                or event.get("pinned_archive_size") != files[fid]["size"]
                or event.get("response_sha256") != _sha(raw) or event.get("body_bytes_read") != len(raw)
                or event.get("response_headers", {}).get("content-range") != f"bytes {start}-{end}/{files[fid]['size']}"):
            raise ValueError("Original directory range lacks matching acquisition evidence")
        members = graz._central_members(raw)
        if (directory.get("archive") != files[fid] or directory.get("members") != members
                or directory.get("directory_sha256") != _sha(raw) or directory.get("member_count") != len(members)):
            raise ValueError("Original directory values differ from central archive bytes")
        for member in members:
            if member["name"].endswith(".png"):
                image_members.setdefault(Path(member["name"]).stem, []).append({"archive_file_id": fid, **member})
    annotation_rows = obj("metadata/graz-annotation-zip-members.json")
    annotations = {row["name"]: graz._member_fields(row) for row in annotation_rows}
    if len(annotations) != len(annotation_rows):
        raise ValueError("Duplicate original annotation member")
    selected = []
    for row in chosen:
        stem = row["filestem"]
        matches = image_members.get(stem, [])
        annotation = annotations.get(f"supervisely/wrist/ann/{stem}.json")
        if len(matches) != 1 or annotation is None:
            raise ValueError("New reservation candidate requires unique original image/annotation archive members")
        patient = row["source_csv_row"]["patient_id"]
        selected.append({"selection_index": len(selected), "filestem": stem,
            "patient_id": patient, "patient_group": f"graz:14825193:v2:patient:{patient}",
            "study_number": row["source_csv_row"]["study_number"], "source_csv_row": row["source_csv_row"],
            "source_candidate_metadata": row, "image_member": matches[0],
            "annotation_member": {"archive_file_id": 34268819, **annotation},
            "purpose": "evaluation_only", "partition": "evaluation_reserve",
            "prior_annotation_probe": patient in DEVELOPMENT_PROBE_PATIENTS,
            "previous_annotation_development_probe": patient in DEVELOPMENT_PROBE_PATIENTS,
            "original_polygon_reverified": False, "reference_state": None})
    def full_patient_rows(ids, partition):
        return [{"filestem": row["filestem"], "source_id": "figshare:14825193:v2:" + row["filestem"],
            "patient_id": row["patient_id"], "patient_group": f"graz:14825193:v2:patient:{row['patient_id']}",
            "study_number": row["study_number"], "source_csv_row": row, "partition": partition,
            "production_eligible": False} for row in sorted(csv_rows, key=lambda row: row["filestem"])
            if row["patient_id"] in ids]
    new_rows = full_patient_rows(patients, "evaluation_reserve")
    old_rows = full_patient_rows(legacy_by_patient, "legacy_development_excluded")
    def reservations(ids, rows):
        return [{"patient_id": patient, "patient_group": f"graz:14825193:v2:patient:{patient}",
            "all_csv_filestems": [row["filestem"] for row in rows if row["patient_id"] == patient],
            "source_study_numbers": sorted({row["study_number"] for row in rows if row["patient_id"] == patient}, key=int),
            "all_patient_images_reserved": True, "production_eligible": False,
            "previous_annotation_development_probe": patient in DEVELOPMENT_PROBE_PATIENTS}
            for patient in sorted(ids, key=int)]
    summary = {"version": VERSION, "status": "metadata_reserved", "purpose": "evaluation_only",
        "validation_mode": "synthetic_fixture" if synthetic_fixture else "pinned_original_metadata",
        "candidate_scope": _counts([row["source_csv_row"] for row in selected]),
        "all_new_patient_csv_scope": _counts([row["source_csv_row"] for row in new_rows]),
        "legacy_patient_csv_scope": _counts([row["source_csv_row"] for row in old_rows]),
        "previous_annotation_probe_patients": sorted(patients & DEVELOPMENT_PROBE_PATIENTS, key=int),
        "full_pipeline_blind_test_claim": False, "reference_ready": False,
        "only_positive_metadata_candidates": True, "negative_references": 0,
        "image_bytes_downloaded": 0, "images_decoded": 0, "model_calls": 0, "network_requests": 0,
        "source_groups": 1, "clinical_exam_count": None, "cross_source_patient_independence": False,
        "planned_image_compressed_bytes": sum(row["image_member"]["compressed_size"] for row in selected),
        "whole_archive_md5_verified": False,
        "production_exclusion_status": "metadata_reservation_only; consuming production connectors must enforce every reserved source patient before sampling",
        "limitations": ["Original polygon/image verification remains pending; candidate labels are not clinical truth.",
            "All new and legacy patient images remain evaluation-only; no source-normal, absence or abstention truth is created.",
            "Two source patients had original annotation probes used in prior development; no full-pipeline blind claim.",
            "Byte/pixel identity unions alone do not enforce an unseen image of the same reserved patient."]}
    if not synthetic_fixture and (summary["candidate_scope"] != {"images": 17, "source_patients": 10, "source_patient_study_keys": 11}
            or summary["all_new_patient_csv_scope"] != {"images": 50, "source_patients": 10, "source_patient_study_keys": 27}
            or summary["legacy_patient_csv_scope"] != {"images": 39, "source_patients": 12, "source_patient_study_keys": 22}):
        raise ValueError("Pinned production reservation scope differs from the original source")
    selection = {"version": VERSION, "purpose": "evaluation_only", "selected": selected,
        "selection_policy": "all nonlegacy historical-eligible candidates in original filestem order; patient-wide freeze before acquisition",
        "legacy_selection_sha256": _sha(read("selection.json")), "summary": summary,
        "source_pins": {name: {"sha256": _sha(raw), "bytes": len(raw)} for name, raw in sorted(blobs.items())}}
    return {**{"source/" + name: raw for name, raw in blobs.items()},
        "selection.json": _encoded(selection), "selected.jsonl": _jsonl(selected),
        "patients.json": _encoded(reservations(patients, new_rows)), "patient-images.jsonl": _jsonl(new_rows),
        "legacy-patients.json": _encoded(reservations(legacy_by_patient, old_rows)),
        "legacy-patient-images.jsonl": _jsonl(old_rows), "summary.json": _encoded(summary)}


def freeze_graz_patient_reserve(source_root: Path, output: Path, *, synthetic_fixture: bool = False) -> dict:
    """Atomically create a new portable metadata freeze without replacement."""
    source_root, output = Path(source_root).resolve(strict=True), Path(output).absolute()
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(source_root):
        raise ValueError("Reservation requires a new directory outside the immutable source")
    payload = derive_graz_patient_reserve(source_root, synthetic_fixture=synthetic_fixture)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".graz-reserve-", dir=output.parent))
    try:
        for name, raw in payload.items():
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        manifest = {"version": VERSION, "purpose": "evaluation_only", "contract": contract(),
            "validation_mode": "synthetic_fixture" if synthetic_fixture else "pinned_original_metadata",
            "artifacts": {name: {"sha256": _sha(raw), "bytes": len(raw)} for name, raw in sorted(payload.items())}}
        (stage / "manifest.json").write_bytes(_encoded(manifest))
        result = verify_graz_patient_reserve(stage, synthetic_fixture=synthetic_fixture)
        _publish(stage, output)
        return result
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def verify_graz_patient_reserve(output: Path, *, synthetic_fixture: bool = False) -> dict:
    """Read-only source recomputation; manifest resealing cannot bless tampering."""
    root = Path(output).resolve(strict=True)
    manifest = _json(_safe(root, "manifest.json").read_bytes())
    mode = "synthetic_fixture" if synthetic_fixture else "pinned_original_metadata"
    if (manifest.get("version") != VERSION or manifest.get("purpose") != "evaluation_only"
            or manifest.get("contract") != contract() or manifest.get("validation_mode") != mode):
        raise ValueError("Reservation contract/validation mode differs")
    expected = derive_graz_patient_reserve(root / "source", synthetic_fixture=synthetic_fixture)
    inventory = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file() or path.is_symlink()}
    if inventory != set(expected) | {"manifest.json"}:
        raise ValueError("Reservation artifact inventory differs")
    if manifest.get("artifacts") != {name: {"sha256": _sha(raw), "bytes": len(raw)} for name, raw in sorted(expected.items())}:
        raise ValueError("Reservation artifact manifest differs from source recomputation")
    for name, raw in expected.items():
        if _safe(root, name).read_bytes() != raw:
            raise ValueError("Reservation artifact differs from original source recomputation")
    return _json(expected["summary.json"])


# Short public aliases for collection adapters; the long names remain explicit.
freeze_graz_reservation = freeze_graz_patient_reserve
verify_graz_reservation = verify_graz_patient_reserve
