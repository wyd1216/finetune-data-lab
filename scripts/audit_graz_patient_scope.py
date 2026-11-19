"""Pinned GRAZ metadata readiness audit; no downloads, inference or image decoding.

Public functions deliberately remain separate from the production CLI. Source
patient/study keys are scoped to Figshare v2, and candidate labels are discovery
metadata, not a newly verified polygon, a clinical negative, or training data.
"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re

from finetune_data_lab import graz_benchmark as graz
from finetune_data_lab.storage import digest

VERSION = "graz-patient-scope-audit-1"
SELECTION_VERSION = "graz-bone-original-acquisition-1"
METADATA_SHA256 = "2032a9bb9983d45ddd819ab6a5d6ba5b7bcfd853ca094e593920bb726c0f48b7"
PAPER_STUDIES = 10643
PAPER_URL = "https://www.nature.com/articles/s41597-022-01328-z"
SOURCE_URL = "https://doi.org/10.6084/m9.figshare.14825193.v2"
ARTIFACT_NAMES = ("summary.json", "hashes.json", "candidates.jsonl",
    "candidate-decisions.jsonl", "reserved-patient-images.jsonl", "reserved-patients.json")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _encoded(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _json(raw: bytes):
    def reject(value):
        raise ValueError("Nonfinite metadata JSON")
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError("Duplicate metadata JSON key")
            out[key] = value
        return out
    return json.loads(raw, parse_constant=reject, object_pairs_hook=pairs)


def _jsonl(rows: list[dict]) -> bytes:
    return b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False) + "\n").encode() for row in rows)


def patient_scope_contract() -> dict:
    """Bind the audit implementation and the reused, unchanged selection rule."""
    return {"version": VERSION, "implementation_sha256": _sha(Path(__file__).read_bytes()),
        "selection_implementation_sha256": _sha(Path(graz.__file__).read_bytes()),
        "selection_version": SELECTION_VERSION, "source": "figshare:14825193:v2",
        "candidate_policy": "Exclude every CSV image of all 12 frozen source patients; then retain the historical fracture-uncertainty exclusion. No new split or replacement.",
        "study_key_semantics": "Exact (patient_id, study_number) CSV keys, not independently verified clinical examinations.",
        "negative_policy": "No explicit normal/no-bonelesion column; blank fracture tags and absent indexed objects are not clinical negatives."}


def _derive(source_root: Path, parent_reference: Path, *, synthetic_fixture: bool) -> dict[str, bytes]:
    source_root = Path(source_root).resolve(strict=True)
    parent_reference = Path(parent_reference).resolve(strict=True)
    if not source_root.is_dir() or not parent_reference.is_dir():
        raise ValueError("Source and frozen parent must be directories")
    observed: dict[str, dict] = {}

    def read(root: Path, relative: str, scope: str) -> bytes:
        path = root / relative
        if path.is_symlink() or not path.resolve(strict=True).is_relative_to(root) or not path.is_file():
            raise ValueError("Metadata path escapes its immutable input root")
        if path.stat().st_size > 64_000_000:
            raise ValueError("Metadata file exceeds bounded audit size")
        raw = path.read_bytes()
        observed[f"{scope}/{relative}"] = {"sha256": _sha(raw), "bytes": len(raw)}
        return raw

    def parent(relative: str):
        return _json(read(parent_reference, relative, "parent"))

    blobs = {name: read(source_root, "metadata/" + name, "source") for name in graz.SOURCE_NAMES}
    for name, raw in blobs.items():
        if raw != read(parent_reference, "source/metadata/" + name, "parent"):
            raise ValueError("Frozen parent/source metadata bytes differ")
    metadata = _json(blobs["graz-v2-metadata.json"])
    files_list = metadata.get("files", [])
    files = {row["id"]: row for row in files_list}
    if (type(metadata.get("id")) is not int or metadata["id"] != 14825193
            or type(metadata.get("version")) is not int or metadata["version"] != 2
            or len(files_list) != len(graz.FILE_PINS) or set(files) != set(graz.FILE_PINS)
            or metadata.get("license", {}).get("url", "").rstrip("/") != "https://creativecommons.org/licenses/by/4.0"):
        raise ValueError("Pinned Figshare v2 release/license identity differs")
    for fid, (name, size, md5) in graz.FILE_PINS.items():
        expected = {"name": name, "size": size, "computed_md5": md5, "supplied_md5": md5,
            "download_url": f"https://ndownloader.figshare.com/files/{fid}"}
        if any(files[fid].get(key) != value for key, value in expected.items()):
            raise ValueError("Pinned Figshare v2 file identity differs")
    fixed_hashes = {"graz-v2-metadata.json": METADATA_SHA256, "graz-dataset.csv": graz.CSV_SHA256,
        "graz-bonelesion-reference-candidates.jsonl": graz.CANDIDATES_SHA256,
        "graz-annotation-zip-members.json": graz.ANNOTATION_INDEX_SHA256}
    if not synthetic_fixture and any(_sha(blobs[name]) != value for name, value in fixed_hashes.items()):
        raise ValueError("Pinned original metadata/CSV/candidate/index checksum differs")
    selection_raw = read(source_root, "selection.json", "source")
    if selection_raw != read(parent_reference, "source/selection.json", "parent"):
        raise ValueError("Frozen parent/source selection bytes differ")
    selection = _json(selection_raw)
    if selection.get("version") != SELECTION_VERSION:
        raise ValueError("Unsupported frozen selection version")
    expected_pins = {name: {"path": "metadata/" + name, "sha256": _sha(raw), "bytes": len(raw)}
        for name, raw in blobs.items()}
    if selection.get("source_pins") != expected_pins:
        raise ValueError("Selection metadata pins differ from original bytes")

    reader = csv.DictReader(io.StringIO(blobs["graz-dataset.csv"].decode("utf-8-sig")))
    if tuple(reader.fieldnames or ()) != graz.COLUMNS:
        raise ValueError("Pinned CSV schema differs")
    rows = list(reader)
    if not 12 <= len(rows) <= 100_000:
        raise ValueError("CSV row count outside bounded audit scope")
    csv_rows = {}
    line_numbers = {}
    for number, row in enumerate(rows, start=2):
        if (set(row) != set(graz.COLUMNS) or any(not isinstance(v, str) for v in row.values())
                or not re.fullmatch(r"[0-9]+", row["patient_id"])
                or not re.fullmatch(r"[0-9]+", row["study_number"])
                or not re.fullmatch(r"[0-9]{4}_[0-9]{10}_[0-9]{2}_WRI-[LR][123]_[MFO][0-9]{3}", row["filestem"])
                or row["filestem"] in csv_rows):
            raise ValueError("Invalid or duplicate CSV image/patient/study identity")
        # The pinned full CSV includes two literal O gender entries. Preserve
        # them as provided; the positive-only legacy selection has only M/F.
        # Accepting O must not permit a filename/CSV identity disagreement.
        if row["filestem"].rsplit("_", 1)[1][0] != row["gender"]:
            raise ValueError("CSV filename/gender identity differs")
        csv_rows[row["filestem"]] = row
        line_numbers[row["filestem"]] = number
    candidates = [_json(line) for line in blobs["graz-bonelesion-reference-candidates.jsonl"].splitlines() if line.strip()]
    selected, counts = graz._source_selection(candidates, csv_rows)
    if (type(selection.get("seed")) is not int or selection["seed"] != 42
            or type(selection.get("target_patients")) is not int or selection["target_patients"] != 12
            or selection.get("purpose") != "evaluation_only" or selection.get("selected") != selected
            or any(selection.get(key) != value for key, value in counts.items())):
        raise ValueError("Frozen 12-patient selection differs from deterministic source algorithm")

    preparation = parent("preparation.json")
    identity = parent("identity_manifest.json")
    references = parent("references.json")
    cases = parent("cases.json")
    provenance = preparation.get("provenance", {})
    expected_status = "synthetic_fixture" if synthetic_fixture else "original_graz_subset_verified"
    if (preparation.get("version") != graz.VERSION or preparation.get("benchmark_type") != graz.BENCHMARK_TYPE
            or preparation.get("status") != "prepared" or preparation.get("selected_patients") != 12
            or preparation.get("reference_rows") != 12
            or preparation.get("selected_patients_by_split") != {"calibration": 4, "holdout": 8}
            or preparation.get("reference_digest") != digest(references)
            or preparation.get("manifest_digest") != digest(identity)
            or preparation.get("case_digest") != digest(cases)
            or provenance.get("status") != expected_status or provenance.get("article_id") != 14825193
            or provenance.get("source_version") != 2 or provenance.get("evaluation_only") is not True
            or provenance.get("selection_sha256") != _sha(selection_raw)
            or provenance.get("source_csv_sha256") != _sha(blobs["graz-dataset.csv"])
            or provenance.get("candidate_index_sha256") != _sha(blobs["graz-bonelesion-reference-candidates.jsonl"])):
        raise ValueError("Frozen parent preparation/CSV/selection binding differs")
    for name, raw in {"selection.json": selection_raw, **{"metadata/" + n: b for n, b in blobs.items()}}.items():
        if provenance.get("source_files_sha256", {}).get(name) != _sha(raw):
            raise ValueError("Frozen parent provenance source hash differs")
    if (identity.get("version") != graz.VERSION or identity.get("benchmark_type") != graz.BENCHMARK_TYPE
            or identity.get("purpose") != "evaluation_only" or identity.get("seed") != 42
            or identity.get("provenance") != provenance or not isinstance(references, list) or len(references) != 12):
        raise ValueError("Frozen parent identity manifest differs")

    reservations = []
    for index, chosen in enumerate(selected):
        ref = references[index]
        stem, patient, study = chosen["filestem"], chosen["patient_id"], chosen["study_number"]
        group = f"graz:14825193:v2:patient:{patient}"
        split = "calibration" if index < 4 else "holdout"
        expected = {"id": f"graz-v2-{stem}-bonelesion", "source_id": f"figshare:14825193:v2:{stem}",
            "selection_index": index, "patient_id": patient, "patient_group": group, "study_number": study,
            "source_csv_row": chosen["source_csv_row"], "split": split, "image_name": stem + ".png"}
        if any(ref.get(key) != value for key, value in expected.items()):
            raise ValueError("Frozen parent reference patient/split differs from original 4/8 reservation")
        members = sorted((r for r in rows if r["patient_id"] == patient), key=lambda r: r["filestem"])
        reservations.append({"source_patient_id": patient, "patient_group": group, "split": split,
            "selection_index": index, "selected_filestem": stem,
            "csv_images": len(members), "source_study_numbers": sorted({r["study_number"] for r in members}),
            "all_csv_filestems": [r["filestem"] for r in members]})
    if identity.get("patient_groups") != [r["patient_group"] for r in reservations]:
        raise ValueError("Frozen patient-group inventory differs")
    ref_by_id = {r["id"]: r for r in references}
    for case in cases:
        ref = ref_by_id.get(case.get("reference_id"))
        if ref is None or any(case.get(key) != ref[key] for key in ("patient_id", "patient_group", "study_number", "split", "image_name")):
            raise ValueError("Frozen case source-patient/split binding differs")
    reserved = {r["source_patient_id"]: r for r in reservations}

    def scope_counts(values):
        return {"images": len(values), "source_patients": len({r["patient_id"] for r in values}),
            "source_patient_study_keys": len({(r["patient_id"], r["study_number"]) for r in values})}

    def annotated_row(row):
        patient, study = row["patient_id"], row["study_number"]
        return {"source_id": "figshare:14825193:v2:" + row["filestem"], "filestem": row["filestem"],
            "source_patient_id": patient, "patient_group": f"graz:14825193:v2:patient:{patient}",
            "source_study_number": study, "source_patient_study_key": [patient, study],
            "source_csv_row_number": line_numbers[row["filestem"]], "source_csv_row": row}

    reserved_rows = []
    for row in sorted(rows, key=lambda r: r["filestem"]):
        if row["patient_id"] in reserved:
            reservation = reserved[row["patient_id"]]
            reserved_rows.append(annotated_row(row) | {"frozen_split": reservation["split"],
                "is_original_selected_image": row["filestem"] == reservation["selected_filestem"],
                "reason": "all_images_of_frozen_source_patient_reserved"})
    decisions, accepted = [], []
    for candidate in sorted(candidates, key=lambda r: r["filestem"]):
        row = candidate["source_csv_row"]
        reasons = []
        if row["patient_id"] in reserved:
            reasons.append("frozen_source_patient_reserved")
        if row["diagnosis_uncertain"] == "1":
            reasons.append("historical_fracture_uncertainty_exclusion")
        value = annotated_row(row) | {"metadata_candidate": not reasons, "excluded_reasons": reasons,
            "source_class": "bonelesion", "source_candidate_metadata": candidate,
            "original_polygon_reverified": False, "clinical_truth_verified": False,
            "production_eligible": False, "purpose": "metadata_readiness_only", "assigned_split": None}
        decisions.append(value)
        if not reasons:
            accepted.append(value)
    selected_ids = {r["filestem"] for r in selected}
    candidate_rows = [c["source_csv_row"] for c in candidates]
    historical_rows = [r for r in candidate_rows if r["diagnosis_uncertain"] != "1"]
    new_rows = [r["source_csv_row"] for r in accepted]
    csv_counts = scope_counts(rows)
    summary = {"version": VERSION, "status": "metadata_audited", "purpose": "metadata_readiness_only",
        "validation_mode": "synthetic_fixture" if synthetic_fixture else "pinned_original_metadata",
        "source": {"id": "figshare:14825193:v2", "url": SOURCE_URL, "license": "cc-by-4.0", "modality": "pediatric wrist XR"},
        "verification_scope": "Pinned source metadata/CSV/candidate index and frozen parent selection/reference provenance; no image, archive-range, or polygon revalidation.",
        "csv": csv_counts | {"columns": list(graz.COLUMNS)},
        "paper_study_comparison": {"source": PAPER_URL, "paper_reported_studies": PAPER_STUDIES,
            "csv_patient_study_keys": csv_counts["source_patient_study_keys"],
            "difference": csv_counts["source_patient_study_keys"] - PAPER_STUDIES,
            "applies_to_original_release": not synthetic_fixture, "reconciled": False,
            "interpretation": "CSV composite keys and the paper study count are different counts; no clinical examination count is inferred."},
        "frozen_reservation": scope_counts([r["source_csv_row"] for r in reserved_rows]) | {
            "selected_images": len(selected_ids), "patients_by_split": {"calibration": 4, "holdout": 8},
            "csv_images_by_split": dict(sorted(Counter(r["frozen_split"] for r in reserved_rows).items())),
            "all_patient_images_excluded": True, "original_selection_and_splits_unchanged": True},
        "csv_outside_reserved_patients": scope_counts([r for r in rows if r["patient_id"] not in reserved]),
        "bonelesion_index": scope_counts(candidate_rows), "after_historical_uncertainty_filter": scope_counts(historical_rows),
        "bonelesion_reserved_patients": scope_counts([r for r in candidate_rows if r["patient_id"] in reserved]),
        "bonelesion_outside_reserved_patients": scope_counts([r for r in candidate_rows if r["patient_id"] not in reserved]),
        "new_positive_metadata_candidates": scope_counts(new_rows),
        "candidate_exclusion_reason_counts": dict(sorted(Counter(reason for r in decisions for reason in r["excluded_reasons"]).items())),
        "negative_supervision": {"explicit_normal_column": None, "explicit_no_bonelesion_column": None,
            "fracture_visible_csv_counts": dict(sorted(Counter(r["fracture_visible"] for r in rows).items())),
            "blank_fracture_is_clinical_negative": False, "unindexed_bonelesion_is_clinical_negative": False,
            "clinical_negative_labels_derived": 0},
        "readiness": {"metadata_candidate_scope_ready": True, "new_patient_split_assigned": False,
            "original_polygon_and_image_checks_pending": True, "new_sft_samples": 0,
            "source_patient_ids_reliable_within_pinned_release": True,
            "cross_source_patient_independence_verified": False, "clinical_ground_truth_verified": False,
            "diagnosis_uncertain_semantics": "Fracture annotation uncertainty only; absence does not validate bonelesion.",
            "next_step": "Freeze a new patient-level evaluation design before any permitted acquisition; verify original polygon/image pairing, and obtain explicit task-matched negative supervision separately."},
        "network_requests": 0, "model_calls": 0, "images_decoded": 0, "images_downloaded": 0}
    return {"summary.json": _encoded(summary), "hashes.json": _encoded(dict(sorted(observed.items()))),
        "candidates.jsonl": _jsonl(accepted), "candidate-decisions.jsonl": _jsonl(decisions),
        "reserved-patient-images.jsonl": _jsonl(reserved_rows), "reserved-patients.json": _encoded(reservations)}


def audit_graz_patient_scope(source_root: Path, parent_reference: Path, output: Path, *, synthetic_fixture: bool = False) -> dict:
    """Write a new, deterministic metadata audit. Existing output is never reused."""
    source_root, parent_reference = Path(source_root).resolve(strict=True), Path(parent_reference).resolve(strict=True)
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError("Audit output exists; choose a new run directory")
    if output.resolve().is_relative_to(source_root) or output.resolve().is_relative_to(parent_reference):
        raise ValueError("Audit output must be outside immutable input roots")
    artifacts = _derive(source_root, parent_reference, synthetic_fixture=synthetic_fixture)
    manifest = {"version": VERSION, "purpose": "metadata_readiness_only", "contract": patient_scope_contract(),
        "validation_mode": "synthetic_fixture" if synthetic_fixture else "pinned_original_metadata",
        "inputs": {"source_root": str(source_root), "parent_reference": str(parent_reference)},
        "artifacts": {name: {"sha256": _sha(raw), "bytes": len(raw)} for name, raw in sorted(artifacts.items())}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    for name, raw in artifacts.items():
        (output / name).write_bytes(raw)
    (output / "manifest.json").write_bytes(_encoded(manifest))
    return _json(artifacts["summary.json"])


def verify_graz_patient_scope(output: Path, *, source_root: Path | None = None,
    parent_reference: Path | None = None, synthetic_fixture: bool = False) -> dict:
    """Read-only recomputation against immutable inputs, including every reserved CSV image."""
    output = Path(output).resolve(strict=True)
    manifest_path = output / "manifest.json"
    if manifest_path.is_symlink():
        raise ValueError("Audit manifest must be a regular local file")
    manifest = _json(manifest_path.read_bytes())
    mode = "synthetic_fixture" if synthetic_fixture else "pinned_original_metadata"
    if (manifest.get("version") != VERSION or manifest.get("purpose") != "metadata_readiness_only"
            or manifest.get("contract") != patient_scope_contract() or manifest.get("validation_mode") != mode):
        raise ValueError("Audit contract or explicit validation mode differs")
    inputs = manifest.get("inputs", {})
    source_root = Path(source_root or inputs["source_root"]).resolve(strict=True)
    parent_reference = Path(parent_reference or inputs["parent_reference"]).resolve(strict=True)
    if output.is_relative_to(source_root) or output.is_relative_to(parent_reference):
        raise ValueError("Audit output overlaps immutable input roots")
    expected = _derive(source_root, parent_reference, synthetic_fixture=synthetic_fixture)
    expected_hashes = {name: {"sha256": _sha(raw), "bytes": len(raw)} for name, raw in sorted(expected.items())}
    if manifest.get("artifacts") != expected_hashes or set(p.name for p in output.iterdir()) != set(ARTIFACT_NAMES) | {"manifest.json"}:
        raise ValueError("Audit artifact inventory or recomputed hashes differ")
    for name, raw in expected.items():
        path = output / name
        if path.is_symlink() or not path.is_file() or path.read_bytes() != raw:
            raise ValueError("Audit artifact differs from immutable source recomputation")
    return _json(expected["summary.json"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit_parser = commands.add_parser("audit", help="Create a new pinned metadata audit")
    audit_parser.add_argument("--source-root", type=Path, required=True)
    audit_parser.add_argument("--parent-reference", type=Path, required=True)
    audit_parser.add_argument("--output", type=Path, required=True)
    verify_parser = commands.add_parser("verify", help="Read-only recomputation of an existing audit")
    verify_parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = (audit_graz_patient_scope(args.source_root, args.parent_reference, args.output)
              if args.command == "audit" else verify_graz_patient_scope(args.output))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
