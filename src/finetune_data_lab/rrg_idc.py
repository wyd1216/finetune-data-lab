"""Inspect local IDC series and annotation indexes before requesting CT or MR volumes."""

from collections import Counter, defaultdict
import math

from .rrg import file_sha, require


ANNOTATIONS = {
    "SEG": ("segmented_SeriesInstanceUID", "SegmentedPropertyType_CodeMeanings"),
    "RTSTRUCT": ("referenced_SeriesInstanceUID", "ROINames"),
}
SERIES_COLUMNS = ["collection_id", "PatientID", "StudyInstanceUID", "SeriesInstanceUID", "Modality",
                  "series_size_MB", "source_DOI", "license_short_name"]


def estimated_bytes(series):
    sizes = [row["series_size_MB"] for row in series]
    if any(size is None or not math.isfinite(size) or size < 0 for size in sizes):
        return None
    return round(sum(sizes) * 1_000_000)


def inspect_collection(entries, annotations, labels):
    by_uid = {r["SeriesInstanceUID"]: r for r in entries}
    require(len(by_uid) == len(entries) and all(by_uid), "Missing or repeated series identifier in IDC collection")
    owners = defaultdict(set)
    for row in entries:
        owners[row["StudyInstanceUID"]].add(row["PatientID"])
    invalid = {study for study, patients in owners.items() if not study or len(patients) != 1 or not all(patients)}
    valid = [r for r in entries if r["StudyInstanceUID"] not in invalid]
    studies_by_type = defaultdict(set)
    for row in valid:
        studies_by_type[row["Modality"]].add(row["StudyInstanceUID"])
    reasons = Counter()
    matched = []
    for obj in valid:
        kind = obj["Modality"]
        if kind not in ANNOTATIONS:
            continue
        uid = obj["SeriesInstanceUID"]
        if kind not in annotations:
            reasons["annotation_index_not_supplied"] += 1
            continue
        link = annotations[kind].get(uid)
        if link is None:
            reasons["annotation_not_indexed"] += 1
            continue
        reference_column, label_column = ANNOTATIONS[kind]
        img = by_uid.get(link[reference_column])
        if img is None:
            reasons["image_series_reference_unresolved"] += 1
            continue
        if img["PatientID"] != obj["PatientID"] or img["StudyInstanceUID"] != obj["StudyInstanceUID"]:
            reasons["patient_or_study_reference_mismatch"] += 1
            continue
        if img["Modality"] not in {"MR", "CT"}:
            reasons["reference_outside_ct_mr"] += 1
            continue
        if kind == "SEG" and link["SegmentationType"] != "BINARY":
            reasons["seg_not_binary"] += 1
            continue
        terms = sorted({s for s in (link[label_column] or []) if s and s.strip().casefold() in labels})
        if not terms:
            reasons["no_exact_target_label"] += 1
            continue
        matched.append({"patient_id": img["PatientID"], "study_uid": img["StudyInstanceUID"],
                        "modality": img["Modality"], "image_series_uid": img["SeriesInstanceUID"],
                        "annotation_series_uid": uid, "annotation_type": kind, "source_labels": terms})

    modalities = {}
    for modality in ("CT", "MR"):
        images = [r for r in valid if r["Modality"] == modality]
        studies = studies_by_type[modality]
        refs = [pair for pair in matched if pair["modality"] == modality]
        selected_uids = {pair[key] for pair in refs for key in ("image_series_uid", "annotation_series_uid")}
        modalities[modality] = {
            "patients": len({r["PatientID"] for r in images}), "studies": len(studies), "series": len(images),
            "image_bytes_estimate": estimated_bytes(images),
            "same_study_objects": {k: len(studies & studies_by_type[k]) for k in ("SEG", "RTSTRUCT", "SR")},
            "matched_studies_in_supplied_indexes": len({pair["study_uid"] for pair in refs}) if annotations else None,
            "matched_patients_in_supplied_indexes": len({pair["patient_id"] for pair in refs}) if annotations else None,
            "matched_series_pairs": len(refs) if annotations else None,
            "matched_image_and_annotation_bytes_estimate": estimated_bytes(by_uid[u] for u in sorted(selected_uids))
                                                         if annotations else None,
        }
    return {"modalities": modalities, "known_source_dois": sorted({r["source_DOI"] for r in entries if r["source_DOI"]}),
            "licenses": sorted({r["license_short_name"] for r in entries if r["license_short_name"]}),
            "rows_with_unresolved_study_or_patient": len(entries) - len(valid), "annotation_reasons": dict(reasons),
            "ct_mr_study_union": len(studies_by_type["CT"] | studies_by_type["MR"]),
            "matched_study_union": len({r["study_uid"] for r in matched}) if annotations else None,
            "paired_original_report_count": None,
            "candidate_pairs": sorted(matched, key=lambda r: (r["study_uid"], r["image_series_uid"], r["annotation_series_uid"]))}


def inspect_sources(index, collections, target_labels, *, seg_index=None, rtstruct_index=None, collection_contains=()):
    import pyarrow.parquet as pq

    requested = set(collections)
    if collection_contains:
        available = pq.read_table(index, columns=["collection_id"]).column(0).unique().to_pylist()
        for fragment in collection_contains:
            term = fragment.strip().casefold()
            matches = {name for name in available if name and term and term in name.casefold()}
            require(matches, f"No IDC collection matches {fragment!r}")
            requested.update(matches)
    requested = sorted(requested)
    labels = {label.strip().casefold() for label in target_labels}
    require(requested and labels and "" not in labels, "Specify collections and nonempty target labels")
    paths = {"series": index}
    paths.update({kind: path for kind, path in (("SEG", seg_index), ("RTSTRUCT", rtstruct_index)) if path is not None})
    versions = {(pq.read_schema(path).metadata or {}).get(b"idc_index_data_version") for path in paths.values()}
    require(len(versions) == 1 and all(versions), "Use official IDC indexes from the same identifiable release")
    entries = pq.read_table(index, columns=SERIES_COLUMNS, filters=[("collection_id", "in", requested)]).to_pylist()
    grouped = defaultdict(list)
    for row in entries:
        grouped[row["collection_id"]].append(row)
    require(set(grouped) == set(requested), f"Collections absent from IDC index: {sorted(set(requested) - grouped.keys())}")
    annotations = {}
    for kind, (reference, terms) in ANNOTATIONS.items():
        if kind not in paths:
            continue
        ids = sorted({r["SeriesInstanceUID"] for r in entries if r["Modality"] == kind})
        columns = ["SeriesInstanceUID", reference, terms] + (["SegmentationType"] if kind == "SEG" else [])
        data = pq.read_table(paths[kind], columns=columns, filters=[("SeriesInstanceUID", "in", ids)]).to_pylist() if ids else []
        annotations[kind] = {r["SeriesInstanceUID"]: r for r in data}
        require(len(annotations[kind]) == len(data), f"Ambiguous {kind} index rows")
    results = {c: inspect_collection(grouped[c], annotations, labels) for c in requested}
    shortlist = []
    for collection, result in results.items():
        for modality, stats in result["modalities"].items():
            patients = stats["matched_patients_in_supplied_indexes"]
            size = stats["matched_image_and_annotation_bytes_estimate"]
            if patients and size:
                shortlist.append({"collection": collection, "modality": modality, "candidate_patients": patients,
                                  "candidate_studies": stats["matched_studies_in_supplied_indexes"],
                                  "estimated_bytes": size, "candidate_patients_per_estimated_GB": patients * 1e9 / size})
    shortlist.sort(key=lambda r: (-r["candidate_patients_per_estimated_GB"], r["collection"], r["modality"]))
    return {"version": "idc-rrg-source-preflight-1", "idc_index_version": versions.pop().decode(),
            "index_sha256": {k: file_sha(path) for k, path in paths.items()}, "exact_target_labels": sorted(labels),
            "checked_annotation_types": sorted(annotations),
            "scope": "metadata candidates only; source disease, contour geometry and report contents require verification",
            "shortlist_scope": "metadata inspection order by source patients per estimated GB, before task and reservation checks",
            "metadata_shortlist": shortlist, "collections": results}
