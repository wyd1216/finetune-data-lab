"""Read-only, header-only CT-source reference checks for DICOM SEG.

This gate binds a SEG's original Series UID to supplied NBIA metadata. A SOP
intersection can never substitute another CT series for that original UID.
Pixels, physical alignment, segment semantics and medical truth are not tested.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re

VERSION = "seg-ct-source-references-1"
SEG_STORAGE = "1.2.840.10008.5.1.4.1.1.66.4"
CT_STORAGE = "1.2.840.10008.5.1.4.1.1.2"
MAX_SEG_BYTES = 320_000_000
MAX_METADATA_ROWS = 100_000
MAX_SOP_ROWS = 100_000
MAX_FRAMES = 100_000
_UID = re.compile(r"[0-9]+(?:\.[0-9]+)*")
_META_FIELDS = {"PatientID", "StudyInstanceUID", "SeriesInstanceUID", "Modality", "ImageCount"}


class SegReferenceError(ValueError):
    """The caller's input structure, file or source read is unsupported."""


def _require(condition, reason):
    if not condition:
        raise SegReferenceError(reason)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _json_hash(value):
    try:
        payload = json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError, OverflowError) as exc:
        raise SegReferenceError("Inputs must be finite JSON values") from exc
    return _sha(payload)


def _text(value, label):
    _require(isinstance(value, str) and value and value.strip() == value,
             "Invalid "+label)
    return value


def _uid(value, label):
    value = _text(value, label)
    _require(len(value) <= 64 and bool(_UID.fullmatch(value))
             and all(len(part) == 1 or not part.startswith("0") for part in value.split(".")),
             "Invalid "+label)
    return value


def _count(value, label, maximum=MAX_SOP_ROWS):
    if type(value) is int:
        result = value
    elif isinstance(value, str) and re.fullmatch(r"[1-9][0-9]*", value):
        result = int(value)
    else:
        raise SegReferenceError("Invalid "+label)
    _require(1 <= result <= maximum, "Invalid "+label)
    return result


def _metadata(rows):
    _require(isinstance(rows, list) and 0 < len(rows) <= MAX_METADATA_ROWS,
             "series_metadata must be a nonempty bounded list of NBIA objects")
    _json_hash(rows)
    result = {}
    for row in rows:
        _require(isinstance(row, dict) and _META_FIELDS <= set(row),
                 "Missing required NBIA series metadata fields")
        uid = _uid(row["SeriesInstanceUID"], "metadata SeriesInstanceUID")
        _require(uid not in result, "Duplicate metadata SeriesInstanceUID")
        result[uid] = {"PatientID": _text(row["PatientID"], "metadata PatientID"),
            "StudyInstanceUID": _uid(row["StudyInstanceUID"], "metadata StudyInstanceUID"),
            "SeriesInstanceUID": uid, "Modality": _text(row["Modality"], "metadata Modality"),
            "ImageCount": _count(row["ImageCount"], "metadata ImageCount")}
    return result


def _inventory(value):
    """The map key explicitly binds each original API response to its series."""
    if value is None:
        return None
    _require(isinstance(value, dict) and len(value) <= MAX_METADATA_ROWS,
             "sop_inventory must map SeriesInstanceUID to its original SOP list")
    _json_hash(value)
    result = {}
    for series, rows in value.items():
        _uid(series, "inventory SeriesInstanceUID")
        _require(isinstance(rows, list) and len(rows) <= MAX_SOP_ROWS,
                 "Each SOP inventory must be a bounded list")
        normalized = []
        for row in rows:
            if isinstance(row, str):
                normalized.append({"SOPInstanceUID": _uid(row, "inventory SOPInstanceUID")})
                continue
            _require(isinstance(row, dict) and "SOPInstanceUID" in row,
                     "Each NBIA SOP object requires SOPInstanceUID")
            item = {"SOPInstanceUID": _uid(row["SOPInstanceUID"], "inventory SOPInstanceUID")}
            for field in ("SeriesInstanceUID", "StudyInstanceUID", "PatientID", "SOPClassUID"):
                if field in row:
                    item[field] = (_text(row[field], "inventory "+field) if field == "PatientID"
                                   else _uid(row[field], "inventory "+field))
            normalized.append(item)
        result[series] = normalized
    return result


def _file(path):
    _require(isinstance(path, (str, Path)), "seg_path must be a local path")
    path = Path(path).absolute()
    _require(not any(p.is_symlink() for p in (path, *path.parents)) and path.is_file(),
             "SEG must be a regular nonsymlink local file")
    before = path.stat()
    _require(0 < before.st_size <= MAX_SEG_BYTES, "SEG file is empty or exceeds bounded scope")
    raw = path.read_bytes()
    after = path.stat()
    fingerprint = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_mode)
    _require(fingerprint(before) == fingerprint(after) and len(raw) == after.st_size,
             "SEG changed while reading")
    return path, raw, fingerprint(after), fingerprint


def audit_seg_references(seg_path, series_metadata, sop_inventory=None) -> dict:
    """Validate original SEG reference identities without reading pixel values.

    ``series_metadata`` is a list of original NBIA objects; required keys are
    PatientID, StudyInstanceUID, SeriesInstanceUID, Modality and ImageCount.
    ``sop_inventory`` optionally maps each exact CT Series UID to its complete
    original API SOP list (strings or objects containing SOPInstanceUID).

    Caller-structure errors raise :class:`SegReferenceError`. Validly structured
    but inconsistent source/reference evidence returns ``quarantined``. Even a
    ``references_validated`` result has production_eligible=False and establishes
    neither geometry, pixel correctness, medical truth nor training readiness.
    """
    metadata_digest = _json_hash(series_metadata)
    inventory_digest = _json_hash(sop_inventory) if sop_inventory is not None else None
    metadata = _metadata(series_metadata)
    inventory = _inventory(sop_inventory)
    _require(_json_hash(series_metadata) == metadata_digest
             and (_json_hash(sop_inventory) if sop_inventory is not None else None) == inventory_digest,
             "Reference inputs changed during validation")
    path, raw, fingerprint, stat_fingerprint = _file(seg_path)
    try:
        import pydicom
    except ImportError:
        raise RuntimeError("SEG reference audit requires optional ct dependency pydicom") from None
    try:
        ds = pydicom.dcmread(io.BytesIO(raw), stop_before_pixels=True, force=False)
    except Exception as exc:
        raise SegReferenceError("Cannot parse SEG header: "+type(exc).__name__) from exc
    _require("PixelData" not in ds, "Header-only reader unexpectedly loaded PixelData")
    issues = []

    def issue(code, **details):
        issues.append({"code": code, **details})

    def source_uid(value, field):
        try:
            return _uid(value, field)
        except SegReferenceError:
            issue("invalid_source_uid", field=field, value=str(value or ""))
            return None

    identity = {field: str(getattr(ds, field, "")) or None for field in
                ("PatientID", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "SOPClassUID",
                 "FrameOfReferenceUID", "Modality")}
    for field in ("StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "FrameOfReferenceUID"):
        source_uid(identity[field], field)
    if not identity["PatientID"]:
        issue("missing_source_patient_id")
    if identity["SOPClassUID"] != SEG_STORAGE or identity["Modality"] != "SEG":
        issue("source_is_not_seg_storage")
    meta = getattr(ds, "file_meta", None)
    syntax = str(getattr(meta, "TransferSyntaxUID", "")) or None
    if (str(getattr(meta, "MediaStorageSOPClassUID", "")) != identity["SOPClassUID"]
            or str(getattr(meta, "MediaStorageSOPInstanceUID", "")) != identity["SOPInstanceUID"]):
        issue("file_meta_sop_identity_mismatch")
    try:
        if syntax is None or not pydicom.uid.UID(syntax).is_transfer_syntax:
            issue("unknown_transfer_syntax", value=syntax)
    except ValueError:
        issue("unknown_transfer_syntax", value=syntax)
    own_metadata = metadata.get(identity["SeriesInstanceUID"])
    if own_metadata is None:
        issue("seg_series_missing_from_metadata", series_uid=identity["SeriesInstanceUID"])
    else:
        for field in ("PatientID", "StudyInstanceUID", "Modality"):
            if own_metadata[field] != identity[field]:
                issue("seg_metadata_identity_mismatch", field=field,
                      source_value=identity[field], metadata_value=own_metadata[field])

    def reference(item, location):
        uid = source_uid(str(getattr(item, "ReferencedSOPInstanceUID", "")), location+".ReferencedSOPInstanceUID")
        klass = str(getattr(item, "ReferencedSOPClassUID", ""))
        if klass != CT_STORAGE:
            issue("source_reference_is_not_supported_ct", location=location, sop_class_uid=klass)
        if hasattr(item, "ReferencedFrameNumber"):
            issue("unsupported_classic_ct_frame_reference", location=location)
        return uid

    globals_by_series, global_uids, global_series = [], [], []
    groups = getattr(ds, "ReferencedSeriesSequence", [])
    if len(groups) != 1:
        issue("referenced_ct_series_not_unique", count=len(groups))
    for index, group in enumerate(groups):
        location = f"ReferencedSeriesSequence[{index}]"
        series = source_uid(str(getattr(group, "SeriesInstanceUID", "")), location+".SeriesInstanceUID")
        if series:
            global_series.append(series)
        objects = getattr(group, "ReferencedInstanceSequence", [])
        if not objects:
            issue("empty_global_source_references", location=location)
        uids = [reference(item, location+f".ReferencedInstanceSequence[{i}]") for i, item in enumerate(objects)]
        uids = [uid for uid in uids if uid is not None]
        if len(uids) != len(set(uids)):
            issue("duplicate_global_source_sop", series_uid=series)
        globals_by_series.append({"series_uid": series, "ct_sop_uids": sorted(set(uids)), "reference_count": len(objects)})
        global_uids.extend(uids)
    if not global_uids:
        issue("empty_global_source_sop_set")
    original_series = global_series[0] if len(groups) == len(global_series) == 1 else None
    referenced_metadata = metadata.get(original_series)
    if original_series is not None:
        if referenced_metadata is None:
            issue("referenced_ct_series_missing_from_metadata", series_uid=original_series)
        else:
            if referenced_metadata["Modality"] != "CT":
                issue("referenced_series_is_not_ct", series_uid=original_series,
                      modality=referenced_metadata["Modality"])
            for field in ("PatientID", "StudyInstanceUID"):
                if referenced_metadata[field] != identity[field]:
                    issue("referenced_ct_identity_mismatch", series_uid=original_series, field=field,
                          source_value=identity[field], metadata_value=referenced_metadata[field])

    try:
        frame_count = _count(str(getattr(ds, "NumberOfFrames", "")), "SEG NumberOfFrames", MAX_FRAMES)
    except SegReferenceError:
        frame_count = None
        issue("invalid_source_frame_count")
    functional = getattr(ds, "PerFrameFunctionalGroupsSequence", [])
    if frame_count is None or len(functional) != frame_count:
        issue("source_functional_group_count_mismatch", declared=frame_count, actual=len(functional))
    frame_rows, frame_uids = [], []
    for index, frame in enumerate(functional):
        current = []
        for derivation_index, derivation in enumerate(getattr(frame, "DerivationImageSequence", [])):
            for source_index, item in enumerate(getattr(derivation, "SourceImageSequence", [])):
                location = f"PerFrameFunctionalGroupsSequence[{index}].DerivationImageSequence[{derivation_index}].SourceImageSequence[{source_index}]"
                uid = reference(item, location)
                if uid:
                    current.append(uid)
        if not current:
            issue("empty_per_frame_source_references", frame_index=index)
        if len(current) != len(set(current)):
            issue("duplicate_per_frame_source_sop", frame_index=index)
        frame_rows.append({"frame_index": index, "ct_sop_uids": sorted(set(current))})
        frame_uids.extend(current)
    if not frame_uids:
        issue("empty_per_frame_source_sop_set")

    recursive_uids, nested_series, nested_studies = [], [], []

    def walk(dataset, location="root"):
        if hasattr(dataset, "ReferencedSOPInstanceUID"):
            uid = reference(dataset, location)
            if uid:
                recursive_uids.append(uid)
        if location != "root" and hasattr(dataset, "SeriesInstanceUID"):
            value = source_uid(str(dataset.SeriesInstanceUID), location+".SeriesInstanceUID")
            if value:
                nested_series.append({"location": location, "series_uid": value})
        if location != "root" and hasattr(dataset, "StudyInstanceUID"):
            value = source_uid(str(dataset.StudyInstanceUID), location+".StudyInstanceUID")
            if value:
                nested_studies.append({"location": location, "study_uid": value})
        for element in dataset:
            if element.VR == "SQ":
                for index, child in enumerate(element.value):
                    walk(child, location+"."+(element.keyword or str(element.tag))+f"[{index}]")

    walk(ds)
    global_set, frame_set, recursive_set = set(global_uids), set(frame_uids), set(recursive_uids)
    if identity["SOPInstanceUID"] in recursive_set:
        issue("seg_cannot_be_its_own_ct_source", sop_uid=identity["SOPInstanceUID"])
    if global_set != frame_set:
        issue("global_per_frame_source_sop_mismatch", global_only=sorted(global_set-frame_set),
              per_frame_only=sorted(frame_set-global_set))
    if recursive_set != global_set or recursive_set != frame_set:
        issue("recursive_source_sop_mismatch", recursive_only=sorted(recursive_set-(global_set&frame_set)),
              missing_recursive=sorted((global_set|frame_set)-recursive_set))
    if {row["series_uid"] for row in nested_series} != set(global_series):
        issue("nested_referenced_series_mismatch", nested_series_uids=sorted({r["series_uid"] for r in nested_series}),
              global_series_uids=sorted(set(global_series)))
    for row in nested_studies:
        if row["study_uid"] != identity["StudyInstanceUID"]:
            issue("nested_referenced_study_mismatch", **row)

    inventory_reports = []
    membership_validated = False
    if inventory is not None:
        owners = {}
        for series, entries in inventory.items():
            for entry in entries:
                owners.setdefault(entry["SOPInstanceUID"], set()).add(series)
        for sop, series_uids in sorted(owners.items()):
            if len(series_uids) > 1:
                issue("inventory_sop_series_ownership_conflict", sop_uid=sop,
                      series_uids=sorted(series_uids))
        for series, entries in sorted(inventory.items()):
            row = metadata.get(series)
            uids = [entry["SOPInstanceUID"] for entry in entries]
            duplicates = sorted(uid for uid, count in Counter(uids).items() if count > 1)
            if row is None:
                issue("inventory_series_missing_from_metadata", series_uid=series)
            elif row["Modality"] != "CT":
                issue("inventory_series_is_not_ct", series_uid=series)
            if duplicates:
                issue("duplicate_inventory_sop", series_uid=series, sop_uids=duplicates)
            count_matches = row is not None and len(uids) == len(set(uids)) == row["ImageCount"]
            if not count_matches:
                issue("inventory_complete_count_mismatch", series_uid=series, actual_rows=len(uids),
                      unique_sops=len(set(uids)), metadata_count=row["ImageCount"] if row else None)
            for index, entry in enumerate(entries):
                if "SeriesInstanceUID" in entry and entry["SeriesInstanceUID"] != series:
                    issue("inventory_row_series_mismatch", series_uid=series, row_index=index,
                          row_series_uid=entry["SeriesInstanceUID"])
                for field in ("PatientID", "StudyInstanceUID"):
                    if field in entry and row is not None and entry[field] != row[field]:
                        issue("inventory_row_identity_mismatch", series_uid=series, row_index=index, field=field)
                if "SOPClassUID" in entry and entry["SOPClassUID"] != CT_STORAGE:
                    issue("inventory_row_is_not_supported_ct", series_uid=series, row_index=index)
            required = global_set if series == original_series else set()
            inventory_reports.append({"series_uid": series, "rows": len(entries), "unique_sop_count": len(set(uids)),
                "metadata_image_count": row["ImageCount"] if row else None, "complete_count_matches": count_matches,
                "required_source_sop_uids": sorted(required), "missing_required_sop_uids": sorted(required-set(uids))})
        if original_series not in inventory:
            issue("original_referenced_series_inventory_missing", series_uid=original_series)
        else:
            missing = sorted(global_set-{row["SOPInstanceUID"] for row in inventory[original_series]})
            if missing:
                issue("unknown_source_sop_in_bound_inventory", series_uid=original_series, sop_uids=missing)
            membership_validated = bool(global_set) and not missing

    segments = [{field: str(getattr(item, field, "")) or None for field in
                 ("SegmentNumber", "SegmentLabel", "SegmentDescription", "SegmentAlgorithmType", "SegmentAlgorithmName")}
                for item in getattr(ds, "SegmentSequence", [])]
    current = path.stat()
    _require(stat_fingerprint(current) == fingerprint and _sha(path.read_bytes()) == _sha(raw),
             "SEG changed during header reference audit")
    _require(_json_hash(series_metadata) == metadata_digest
             and (_json_hash(sop_inventory) if sop_inventory is not None else None) == inventory_digest,
             "Reference inputs changed during header reference audit")
    status = "quarantined" if issues else "references_validated"
    return {"version": VERSION, "implementation_sha256": _sha(Path(__file__).read_bytes()),
        "status": status, "production_eligible": False, "issues": issues,
        "source": {"path": str(path), "sha256": _sha(raw), "bytes": len(raw), **identity,
                   "transfer_syntax_uid": syntax, "segmentation_type": str(getattr(ds, "SegmentationType", "")) or None,
                   "number_of_frames": frame_count, "literal_segments": segments},
        "metadata_sha256": metadata_digest, "source_seg_metadata": own_metadata,
        "original_referenced_ct_series_uid": original_series, "referenced_ct_metadata": referenced_metadata,
        "global_references": globals_by_series, "per_frame_references": frame_rows,
        "global_ct_sop_uids": sorted(global_set), "per_frame_ct_sop_uids": sorted(frame_set),
        "recursive_ct_sop_uids": sorted(recursive_set), "recursive_sop_occurrences": dict(sorted(Counter(recursive_uids).items())),
        "all_nested_series_uid_locations": nested_series, "all_nested_study_uid_locations": nested_studies,
        "sop_inventory": {"provided": inventory is not None,
            "sha256": inventory_digest,
            "series": inventory_reports, "source_sop_membership_validated": status == "references_validated" and membership_validated},
        "original_series_uid_substituted_using_sop_overlap": False,
        "pixel_data_loaded": False, "pixel_decode_performed": False, "geometry_validated": False,
        "segment_medical_semantics_validated": False, "medical_truth_validated": False,
        "training_readiness_validated": False, "source_unchanged": True,
        "scope": "Original classic-CT source reference identities only; no geometry, dimensions, mask pixels or medical validation",
        "model_calls": 0, "training_started": False}
