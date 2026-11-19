"""Pre-generation identity reservations, never a claim of medical test validity."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from .storage import digest, read_json, write_json

VERSION = "bone-source-candidate-reservations-1"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def development_document_inputs(release_root: Path | None):
    """Read only manifest-bound published experimental source inventories."""
    documents, watched = set(), {}
    if release_root is None:
        return [], watched
    base = Path(release_root).resolve(strict=True)
    for package in sorted(base.iterdir()):
        if not package.is_dir():
            continue
        manifest_path, source_path = package / "manifest.json", package / "sources.jsonl"
        if not manifest_path.is_file() or not source_path.is_file():
            continue
        manifest = read_json(manifest_path)
        actual = _sha(source_path)
        if manifest.get("artifacts", {}).get("sources.jsonl") != actual:
            raise ValueError("Development source inventory differs from its immutable manifest")
        watched[str(manifest_path)] = _sha(manifest_path)
        watched[str(source_path)] = actual
        for line in source_path.read_text().splitlines():
            if not line:
                continue
            record = json.loads(line)
            if record.get("source") != "pmc":
                continue
            meta = record.get("metadata", {})
            pmcid = meta.get("pmcid")
            if not isinstance(pmcid, str) or not re.fullmatch(r"PMC[1-9][0-9]*", pmcid):
                raise ValueError("Development PMC record has no reliable document identity")
            documents.add("pmcid:" + pmcid)
    return sorted(documents), dict(sorted(watched.items()))


def candidate_patient_reservations(rows, *, seed=42):
    """Reserve reliable source-local patients; no image or case-derived IDs."""
    patients, study_owners, series_owners = {}, {}, {}
    for row in rows:
        patient = row.get("source_patient_id")
        key = row.get("patient_key")
        if (not isinstance(patient, str) or not re.fullmatch(r"EAY131-[0-9]+", patient)
                or key != "tcia:EAY131:v1:" + patient or key in patients):
            raise ValueError("Invalid or duplicate reliable source-patient identity")
        studies, series = set(), set()
        for item in row.get("series", []):
            if item.get("PatientID") != patient:
                raise ValueError("Series patient differs from clinical identity")
            study, sequence = item.get("StudyInstanceUID"), item.get("SeriesInstanceUID")
            if not all(isinstance(x, str) and re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", x) for x in (study, sequence)):
                raise ValueError("Patient reservation requires original Study/Series UIDs")
            if study_owners.setdefault(study, key) != key or series_owners.setdefault(sequence, key) != key:
                raise ValueError("Study or series UID links conflicting patient identities")
            studies.add(study); series.add(sequence)
        if set(row.get("study_uids", [])) != studies:
            raise ValueError("Patient study summary disagrees with its original series")
        patients[key] = {"patient_key": key, "source_patient_id": patient,
            "study_uids": sorted(studies), "series_uids": sorted(series),
            "series_coverage_complete": row.get("series_status") == "observed",
            "all_patient_derivatives_inherit_partition": True}
    ordered = sorted(patients, key=lambda key: digest({"seed": seed, "patient_key": key}))
    # Largest-remainder allocation: fixed counts, then stable randomized identities.
    names, ratios = ("development", "validation", "test"), (0.8, 0.1, 0.1)
    exact = [len(ordered) * r for r in ratios]
    counts = [int(value) for value in exact]
    for index in sorted(range(3), key=lambda i: (-(exact[i] - counts[i]), i))[:len(ordered) - sum(counts)]:
        counts[index] += 1
    result, cursor = [], 0
    for name, count in zip(names, counts, strict=True):
        for key in ordered[cursor:cursor + count]:
            result.append(patients[key] | {"partition": name})
        cursor += count
    return result


def write_candidate_reservations(output: Path, *, development_release_root: Path | None = None):
    """Write a candidate reservation, leaving all source assets unchanged."""
    output = Path(output)
    documents, inputs = development_document_inputs(development_release_root)
    path = output / "eay131/patients.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []
    patients = candidate_patient_reservations(rows)
    complete = bool(patients) and all(row["series_coverage_complete"] for row in patients)
    payload = {"version": VERSION, "purpose": "candidate_patient_reservation_not_validated_test_set",
        "status": "complete" if complete else "partial", "seed": 42,
        "partition_ratios": [0.8, 0.1, 0.1], "patient_assignments": patients,
        "patient_counts": dict(Counter(p["partition"] for p in patients)),
        "development_document_exclusions": documents,
        "input_file_sha256": inputs,
        "source_patient_matrix_sha256": _sha(path) if path.exists() else None,
        "global_patient_independence_established": False,
        "clinical_test_set_ready": False, "medical_labels_validated": False,
        "unknown_patient_sources": {"multicare": "publication_case_groups_only", "btxrd": "train_only_auxiliary_source_group"},
        "limitations": ["Reservations cover source-local clinical identities, not verified primary bone imaging or medical reference truth.",
            "Every future study, slice, image and QA from a reserved patient must inherit its partition.",
            "Existing experimental PMC documents remain development material; their case IDs are not patient IDs.",
            "No production generation or independent medical test evaluation has occurred."]}
    payload["reservation_sha256"] = digest(payload)
    destination = output / "candidate-reservations.json"
    write_json(destination, payload)
    return {"path": destination.name, "sha256": _sha(destination), "status": payload["status"],
            "purpose": payload["purpose"], "patient_counts": payload["patient_counts"],
            "development_document_exclusion_count": len(documents),
            "clinical_test_set_ready": False, "input_file_sha256": inputs}
