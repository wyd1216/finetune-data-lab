"""Bounded source feasibility audit, with no images, synthesis or training output."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from contextlib import nullcontext
from collections import Counter, defaultdict
from html.parser import HTMLParser
from pathlib import Path
from typing import Literal
from urllib.parse import urlencode

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .bone_audit_network import (EAY_PAGE, EAY_ANNOTATION_PAGE, EAY_CLINICAL, EAY_ANNOTATIONS,
    MULTICARE_RECORD, MULTICARE_FILES, NBIA_SERIES, MetadataFetcher, MetadataError,
    MetadataBudget, MetadataFetchError, file_hashes)
from .storage import RunLock, digest, read_json, write_json

AUDIT_VERSION = "bone-source-feasibility-2"
EAY_CLINICAL_SHA256 = "3624215f335b3245443f801d75604f026ac58026104423869f5d4bb4215265fc"
EAY_DIAGNOSES = ("Osteosarcoma", "Chondrosarcoma", "Ewing sarcoma/Peripheral primitive neuroectodermal tumor")
MULTICARE_MD5 = {
    "data_dictionary.csv": "723cb7557a939fe878c60be79c10f7a5",
    "metadata.parquet": "112b1cc572dfd9045faae1a302c40a81",
    "cases.parquet": "3d19b916147bc16fd3bdb556546c52a4",
    "case_images.parquet": "b2d8a946cc15d54ae2feb811fab5aaec",
    "captions_and_labels.csv": "4e78919b2a052022022473802d6b5d80",
}
BONE_TERMS = re.compile(r"\b(?:osteo(?:sarcoma|blastoma|chondroma)|chondro(?:sarcoma|blastoma)|"
    r"ewing(?:[’']s)?\s+sarcoma|giant\s+cell\s+tumou?r|bone\s+(?:tumou?r|sarcoma)|aneurysmal\s+bone\s+cyst)\b", re.I)
RADIOLOGY_MODALITIES = {"CT", "MR", "CR", "DX", "PT", "NM", "XA"}


class BoneSourceAuditConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sources: list[Literal["eay131", "multicare", "btxrd"]] = Field(default_factory=lambda: ["eay131", "multicare", "btxrd"], min_length=1)
    max_download_bytes: int = Field(default=350_000_000, gt=0, le=350_000_000, strict=True)
    max_http_attempts: int = Field(default=80, gt=0, le=80, strict=True)
    retries: int = Field(default=1, ge=0, le=2, strict=True)
    timeout_seconds: float = Field(default=60, gt=0, le=120)
    btxrd_index: Path | None = None
    development_release_root: Path | None = None

    @model_validator(mode="after")
    def unique_sources(self):
        if len(self.sources) != len(set(self.sources)):
            raise ValueError("audit sources must be unique")
        if "btxrd" in self.sources and self.btxrd_index is None:
            raise ValueError("btxrd_index is required for the local BTXRD audit")
        return self


def _jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def _csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(required).issubset(reader.fieldnames or []):
            raise MetadataError("source CSV lacks required reference fields")
        for line, row in enumerate(reader, 2):
            if None in row:
                raise MetadataError("malformed source CSV row")
            yield line, row


def _parquet(path, required):
    import pyarrow.parquet as pq
    source = pq.ParquetFile(path)
    if not set(required).issubset(source.schema_arrow.names):
        raise MetadataError("source Parquet lacks required reference fields")
    for batch in source.iter_batches(batch_size=128, columns=list(required)):
        yield from batch.to_pylist()


def _multicare_rows(path, kind):
    """Decode the pinned release's publication-nested physical Parquet schema.

    The original dictionary documents logical fields, not physical columns.
    Keep source objects and zero-based locators rather than inventing flat rows.
    """
    nested = {"metadata": "article_metadata", "cases": "cases", "case_images": "case_images"}[kind]
    for publication_index, publication in enumerate(_parquet(path, ["article_id", nested])):
        article = publication["article_id"]
        if not isinstance(article, str) or not re.fullmatch(r"PMC[1-9][0-9]*", article):
            raise MetadataError("MultiCaRe publication identity is invalid")
        locator = {"file": kind + ".parquet", "physical_container": nested,
                   "publication_row_zero_based": publication_index, "article_id": article,
                   "observed_top_level_fields": sorted(publication)}
        if kind == "metadata":
            original = publication[nested]
            if (not isinstance(original, dict) or not {"title", "license", "pmcid"}.issubset(original)
                    or original["pmcid"] != article):
                raise MetadataError("MultiCaRe nested metadata identity/fields differ")
            yield {"article_id": article, "title": original["title"], "license": original["license"],
                   "original_article_metadata": original, "source_locator": locator}
            continue
        if not isinstance(publication[nested], list):
            raise MetadataError("MultiCaRe nested case collection must be a list")
        for case_index, original in enumerate(publication[nested]):
            if (not isinstance(original, dict) or {"article_id", "source_locator"} & set(original)
                    or not isinstance(original.get("case_id"), str)
                    or not re.fullmatch(re.escape(article) + r"_[0-9]+", original["case_id"])):
                raise MetadataError("MultiCaRe nested case/publication identity differs")
            case_locator = locator | {"case_index_zero_based": case_index}
            if kind == "cases":
                if "case_text" not in original:
                    raise MetadataError("MultiCaRe nested case lacks original case text")
                yield {"article_id": article, **original, "source_locator": case_locator}
                continue
            images = original.get("case_image_list")
            if not isinstance(images, list):
                raise MetadataError("MultiCaRe nested image collection must be a list")
            for image_index, image in enumerate(images):
                if (not isinstance(image, dict) or {"article_id", "case_id", "source_locator"} & set(image)
                        or not {"image_id", "caption", "text_references"}.issubset(image)):
                    raise MetadataError("MultiCaRe nested image lacks reference fields")
                yield {"article_id": article, "case_id": original["case_id"], **image,
                       "source_locator": case_locator | {"image_index_zero_based": image_index}}


class _Page(HTMLParser):
    def __init__(self, text):
        super().__init__(); self.parts = []; self.rows = []; self.row = None; self.skip = 0
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}: self.skip += 1
        if tag == "tr": self.row = {"text": [], "links": []}
        if tag == "a" and self.row is not None:
            self.row["links"].append(dict(attrs).get("href", ""))

    def handle_endtag(self, tag):
        if tag in {"script", "style"}: self.skip = max(0, self.skip - 1)
        if tag == "tr" and self.row is not None:
            self.rows.append(self.row); self.row = None

    def handle_data(self, value):
        if not self.skip:
            self.parts.append(value)
            if self.row is not None: self.row["text"].append(value)

    def license_row(self, file_url):
        matches = [r for r in self.rows if file_url in r["links"]]
        if len(matches) != 1: return {"value": None, "status": "unknown", "basis": None}
        text = " ".join(" ".join(matches[0]["text"]).split())
        value = next((x for x in ("CC BY 4.0", "CC BY 3.0", "CC0")
                      if re.search(r"(?<![\w-])" + re.escape(x) + r"(?![\w-])", text)), None)
        return {"value": value, "status": "recognized_source_statement" if value else "unknown", "basis": text}


def _receipt(fetcher, path, output):
    hashes = file_hashes(path)
    entry = fetcher.state["cache"].get(path.stem)
    if not entry or entry["hashes"] != hashes:
        raise MetadataError("source receipt does not match its exact cache key")
    return {"url": entry["url"], "path": path.relative_to(output).as_posix(), **hashes}


def _base(source, release, namespace):
    return {"source": source, "release": release, "identity_namespace": namespace,
            "patients": None, "cases": None, "examinations": None, "images": None,
            "generation_ready": False, "medical_ground_truth_validated": False,
            "task_tiers": {"clinical_main": "not_established", "paired_subset": "not_established",
                           "auxiliary": "not_established"}}


def _uid(value):
    return isinstance(value, str) and len(value) <= 64 and bool(re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", value))


def _eay131(fetcher, output):
    page_path = fetcher.download(EAY_PAGE, max_bytes=2_000_000)
    annotation_page_path = fetcher.download(EAY_ANNOTATION_PAGE, max_bytes=2_000_000)
    clinical_path = fetcher.download(EAY_CLINICAL, max_bytes=500_000, expected_sha256=EAY_CLINICAL_SHA256)
    annotation_path = fetcher.download(EAY_ANNOTATIONS, max_bytes=8_500_000)
    page = _Page(page_path.read_text()); annotation_page = _Page(annotation_page_path.read_text())
    clinical = list(_csv(clinical_path, ["Patient ID", "histology"]))
    all_ids = [row["Patient ID"] for _, row in clinical]
    if len(all_ids) != len(set(all_ids)):
        raise MetadataError("EAY131 clinical patient IDs are not unique")
    selected = [(line, row) for line, row in clinical if row["histology"] in EAY_DIAGNOSES]
    if len(selected) > 27 or any(not re.fullmatch(r"EAY131-[0-9]+", r["Patient ID"]) for _, r in selected):
        raise MetadataError("EAY131 fixed clinical release exceeds supported patient scope")
    selected_ids = {row["Patient ID"] for _, row in selected}
    annotations = defaultdict(list)
    for line, row in _csv(annotation_path, ["PatientID", "SeriesInstanceUID", "ReferencedSeriesInstanceUID",
            "TrackingUID", "ClinicalTrialTimePointID", "AnnotationType"]):
        if row["PatientID"] in selected_ids:
            annotations[row["PatientID"]].append({"csv_line": line, "original": row})
    records, errors, uid_owners, receipts = [], [], {}, [_receipt(fetcher, p, output) for p in
        (page_path, annotation_page_path, clinical_path, annotation_path)]
    for line, clinical_row in selected:
        patient = clinical_row["Patient ID"]
        row = {"source_patient_id": patient, "patient_key": f"tcia:EAY131:v1:{patient}",
               "clinical_csv_line": line, "original_clinical": clinical_row,
               "series_status": "not_observed", "series": [], "annotation_rows": annotations[patient],
               "same_lesion_verified": False, "same_encounter_verified": False,
               "primary_bone_site_verified": False, "generation_ready": False}
        try:
            path = fetcher.download(NBIA_SERIES + "?" + urlencode({"Collection": "EAY131", "PatientID": patient, "format": "json"}), max_bytes=2_000_000)
            series = read_json(path)
            if not isinstance(series, list) or any(not isinstance(s, dict) or s.get("PatientID") != patient
                    or s.get("Collection") != "EAY131" or not _uid(s.get("SeriesInstanceUID"))
                    or not _uid(s.get("StudyInstanceUID")) for s in series):
                raise MetadataError("EAY131 series identity/schema mismatch")
            if len({s["SeriesInstanceUID"] for s in series}) != len(series):
                raise MetadataError("EAY131 duplicate series identity")
            for s in series:
                for field in ("SeriesInstanceUID", "StudyInstanceUID"):
                    key = (field, s[field])
                    if key in uid_owners and uid_owners[key] != patient:
                        raise MetadataError("EAY131 UID is assigned to different patient identities")
                    uid_owners[key] = patient
            row.update(series_status="observed", series=series)
            receipts.append(_receipt(fetcher, path, output))
        except MetadataFetchError as exc:
            errors.append({"patient_key": row["patient_key"], "reason": str(exc)})
            row["series_status"] = "request_failed"
        by_uid = {s["SeriesInstanceUID"]: s for s in row["series"]}
        joins = []
        tracks = defaultdict(set)
        for entry in row["annotation_rows"]:
            a = entry["original"]; uid = a["ReferencedSeriesInstanceUID"]
            matched = by_uid.get(uid)
            joins.append({"annotation_csv_line": entry["csv_line"], "referenced_series_uid": uid,
                          "annotation_series_uid": a["SeriesInstanceUID"],
                          "annotation_series_present": a["SeriesInstanceUID"] in by_uid,
                          "match": "patient_and_referenced_series_uid" if matched else "unresolved_reference",
                          "referenced_modality": matched.get("Modality") if matched else None,
                          "annotation_type_original": a["AnnotationType"]})
            if matched and a["TrackingUID"] and a["ClinicalTrialTimePointID"]:
                tracks[(a["TrackingUID"], a["ClinicalTrialTimePointID"])].add(uid)
        row["reference_joins"] = joins
        row["tracking_timepoint_candidates"] = [{"tracking_uid": t, "timepoint_id": time,
            "referenced_series_uids": sorted(uids), "modalities": sorted({by_uid[u].get("Modality", "") for u in uids}),
            "relationship_status": "source_metadata_candidate_only"} for (t, time), uids in sorted(tracks.items())]
        row["radiology_modalities"] = sorted({s.get("Modality") for s in row["series"] if s.get("Modality") in RADIOLOGY_MODALITIES})
        row["body_part_strings"] = sorted({str(s.get("BodyPartExamined", "")) for s in row["series"]})
        row["study_uids"] = sorted({s["StudyInstanceUID"] for s in row["series"]})
        records.append(row)
    _jsonl(output / "eay131/patients.jsonl", records)
    radiology = [s for r in records for s in r["series"] if s.get("Modality") in RADIOLOGY_MODALITIES]
    counts = [s.get("ImageCount") for s in radiology]
    counts_valid = all(type(n) is int and n >= 0 for n in counts)
    result = _base("eay131", "TCIA EAY131 v1 2026-02-16; annotations v2 2026-03-24", "tcia:EAY131:v1")
    licenses = {"clinical": page.license_row(EAY_CLINICAL), "annotation_metadata": annotation_page.license_row(EAY_ANNOTATIONS)}
    result.update(execution_status="partial" if errors else "complete", patients=len(records),
        cases=None, examinations=len({(r["patient_key"], u) for r in records for u in r["study_uids"]}) if not errors else None,
        images=sum(counts) if counts_valid and not errors else None,
        count_semantics="patients: clinical deidentified IDs; examinations: distinct metadata StudyInstanceUID, not proven encounters; images: reported radiology DICOM object counts, not downloaded/decoded images",
        diagnostic_categories=dict(Counter(r["original_clinical"]["histology"] for r in records)),
        patients_with_multiple_radiology_modalities=sum(len(r["radiology_modalities"]) > 1 for r in records),
        patients_with_annotation_rows=sum(bool(r["annotation_rows"]) for r in records),
        reference_join_counts=dict(Counter(j["match"] for r in records for j in r["reference_joins"])),
        series_modalities=dict(Counter(str(s.get("Modality")) for r in records for s in r["series"])),
        licenses=licenses, metadata_license_status="recognized_source_statements" if all(x["value"] for x in licenses.values()) else "blocked_unknown_license",
        image_license_validation="not_downloaded_or_authorized_by_metadata_audit; per-series LicenseURI retained for later check",
        missing_slices_notice_present=bool(re.search(r"missing\s+slices", " ".join(page.parts), re.I)),
        source_receipts=receipts, records_path="eay131/patients.jsonl", issues=errors,
        blockers=["primary bone target not established by patient histology", "volume completeness and geometry unverified",
                  "UID joins are metadata candidates, not verified same lesion or encounter", "no official patient test split verified"],
        task_tiers={"clinical_main": "source_diagnosis_metadata_candidate", "paired_subset": "patient_level_modality_candidates_only", "auxiliary": "reference_segmentation_metadata_candidates"})
    return result


def _multicare(fetcher, output):
    record_path = fetcher.download(MULTICARE_RECORD, max_bytes=500_000)
    record = read_json(record_path)
    if str(record.get("id")) != "20416562" or not isinstance(record.get("files"), list):
        raise MetadataError("MultiCaRe record identity mismatch")
    files = {f["key"]: f for f in record["files"]}
    if len(files) != len(record["files"]): raise MetadataError("duplicate MultiCaRe file keys")
    paths = {}
    for name in MULTICARE_FILES:
        entry = files.get(name, {})
        size = entry.get("size")
        if (entry.get("checksum") != "md5:" + MULTICARE_MD5[name] or type(size) is not int
                or not 0 < size <= 180_000_000):
            raise MetadataError("MultiCaRe fixed file identity/size mismatch")
        paths[name] = fetcher.download(f"https://zenodo.org/records/20416562/files/{name}?download=1",
            max_bytes=180_000_000, expected_size=size, expected_md5=MULTICARE_MD5[name])
    dictionary = list(_csv(paths["data_dictionary.csv"], ["file", "field", "explanation"]))
    metadata = {}
    for row in _multicare_rows(paths["metadata.parquet"], "metadata"):
        article = row["article_id"]
        if not isinstance(article, str) or not re.fullmatch(r"PMC[0-9]+", article) or article in metadata:
            raise MetadataError("MultiCaRe article identity mismatch")
        metadata[article] = row
    selected, seen_cases, issues = {}, set(), []
    for row in _multicare_rows(paths["cases.parquet"], "cases"):
        key = row["case_id"]
        if not isinstance(key, str) or not key or key in seen_cases or row["article_id"] not in metadata:
            raise MetadataError("MultiCaRe case identity/link mismatch")
        seen_cases.add(key)
        article = metadata[row["article_id"]]
        text = str(row["case_text"] or "") + "\n" + str(article["title"] or "")
        if BONE_TERMS.search(text):
            selected[key] = {"case_key": "multicare:20416562:" + key, "source_case_id": key,
                "document_id": row["article_id"], "original_case": row, "article_metadata": article,
                "selection_basis": "literal bone-task term in published title or case text; not a diagnostic classification",
                "global_patient_identity": None, "images": [], "published_modality_labels": [],
                "generation_ready": False}
    image_index = {}
    for row in _multicare_rows(paths["case_images.parquet"], "case_images"):
        if row["case_id"] in selected:
            if row["article_id"] != selected[row["case_id"]]["document_id"]:
                raise MetadataError("MultiCaRe image/article relation conflict")
            key = (row["case_id"], row["image_id"])
            if key in image_index: raise MetadataError("duplicate MultiCaRe case/image relation")
            image_index[key] = row
    image_ids = set(); labels = defaultdict(set); license_counts = Counter()
    for line, row in _csv(paths["captions_and_labels.csv"], ["file_id", "patient_id", "main_image", "license", "image_subtype"]):
        if row["file_id"] in image_ids: raise MetadataError("duplicate MultiCaRe image file identity")
        image_ids.add(row["file_id"])
        key = row["patient_id"]
        if key not in selected: continue
        source = image_index.get((key, row["main_image"]))
        if source is None:
            issues.append({"case_key": selected[key]["case_key"], "file_id": row["file_id"], "reason": "unresolved_case_image_join"})
            continue
        selected[key]["images"].append({"csv_line": line, "original_caption_row": row, "original_case_image": source,
                                      "medical_reference_validated": False})
        labels[key].add(row["image_subtype"]); license_counts[row["license"] or "unknown"] += 1
    for key, row in selected.items():
        row["published_modality_labels"] = sorted(labels[key])
        row["multiple_radiology_modality_candidate"] = len(labels[key] & {"x_ray", "ct", "mri"}) > 1
    _jsonl(output / "multicare/cases.jsonl", [selected[k] for k in sorted(selected)])
    meta = record.get("metadata", {})
    description = meta.get("description", "")
    result = _base("multicare", "Zenodo 20416562 v3.0.1", "multicare:zenodo:20416562:publication-local-case")
    result.update(execution_status="complete", cases=len(seen_cases), images=len(image_ids),
        patients=None, examinations=None, candidate_cases=len(selected),
        candidate_documents=len({r["document_id"] for r in selected.values()}),
        candidate_cases_with_images=sum(bool(r["images"]) for r in selected.values()),
        candidate_images=sum(len(r["images"]) for r in selected.values()),
        candidate_original_main_images=len({(r["document_id"], i["original_caption_row"]["main_image"])
            for r in selected.values() for i in r["images"]}),
        candidate_prefilter={"version": "literal-bone-task-terms-1", "pattern": BONE_TERMS.pattern,
            "scope": "title_or_case_text", "relevance_validated": False,
            "unmatched_rows_are_not_disease_negatives": True},
        candidate_cases_with_published_multiple_modality_labels=sum(r["multiple_radiology_modality_candidate"] for r in selected.values()),
        licenses={"record_license_raw": meta.get("license"), "description_raw": description,
                  "whole_dataset_nc_sa_statement_present": bool(re.search(r"CC\s*BY[ -]NC[ -]SA", description, re.I)),
                  "candidate_caption_license_counts": dict(license_counts), "article_license_validation": "not_revalidated_against_original_article"},
        patient_identity_semantics="published patient/case ID is PMCID plus ordinal; not cross-article/global patient identity",
        count_semantics="cases and image file IDs from full fixed metadata; patients and examinations unknown",
        source_receipts=[_receipt(fetcher, p, output) for p in [record_path, *paths.values()]],
        data_dictionary_fields=len(dictionary), records_path="multicare/cases.jsonl", issues=issues,
        blockers=["whole-dataset index terms do not authorize downstream article/image use", "publication-local patient IDs cannot establish global independence",
                  "source captions may be split/truncated and published labels are not medical truth", "case/image reference joins require original JATS review", "no frozen independent test defined"],
        task_tiers={"clinical_main": "publication_index_candidates_only", "paired_subset": "published_modality_label_candidates_only", "auxiliary": "image_metadata_index_only"})
    return result


def _btxrd(index, output):
    from .curated_source import _entries, _verified, _rows, _keyed, _INDEX_FILES, _safe_file, _validate_source_row
    from . import btxrd
    from .btxrd_quality import evaluate_rows, QUALITY_GATE_VERSION
    index = Path(index).resolve(strict=True)
    manifest = read_json(index / "manifest.json")
    if manifest.get("index_version") != "btxrd-quality-index-1" or manifest.get("producer", {}).get("quality_gate_version") != QUALITY_GATE_VERSION:
        raise MetadataError("unsupported local BTXRD quality index")
    entries = _entries(manifest, expected=_INDEX_FILES); observed = {}
    data = {name: _verified(index, name, entries, observed) for name in entries}
    rows = _rows(data["records.jsonl"]); keyed = _keyed(rows); report = json.loads(data["report.json"])
    if any(r.get("patient_id") is not None or r.get("source_group") != "btxrd:figshare:27865398:v1:dataset" for r in rows):
        raise MetadataError("BTXRD patient/source isolation differs from original scope")
    source_ref = manifest.get("source_corpus", {})
    locator = source_ref.get("path")
    if (not isinstance(locator, str) or not locator or Path(locator).is_absolute()
            or "\\" in locator or "\x00" in locator or source_ref.get("manifest") != "source_manifest.json"):
        raise MetadataError("invalid BTXRD parent metadata locator")
    parent = (index / locator).resolve(strict=True)
    parent_manifest_path = _safe_file(parent, "source_manifest.json")
    if file_hashes(parent_manifest_path)["sha256"] != source_ref.get("manifest_sha256"):
        raise MetadataError("BTXRD parent manifest differs from frozen index")
    parent_manifest = read_json(parent_manifest_path); parent_entries = _entries(parent_manifest)
    original_data = _verified(parent, "source_annotations.jsonl", parent_entries, observed)
    table_data = _verified(parent, "dataset.xlsx", parent_entries, observed)
    if (hashlib.sha256(original_data).hexdigest() != source_ref.get("source_annotations_sha256")
            or hashlib.sha256(table_data).hexdigest() != source_ref.get("table_sha256")
            or parent_manifest.get("source_archive", {}).get("sha256") != source_ref.get("archive_sha256")):
        raise MetadataError("BTXRD parent annotation/table provenance differs")
    original = _keyed(_rows(original_data)); table = btxrd._table_rows(table_data)
    if set(original) != set(keyed) or len(table) != len(original):
        raise MetadataError("BTXRD metadata cohort does not cover original table")
    for number, labels in table:
        key = f"figshare:27865398:v1:{labels['image_id']}"
        if key not in original:
            raise MetadataError("BTXRD table source identity differs")
        _validate_source_row(original[key], labels, number, parent_entries)
    checked = []
    for row in rows:
        source = original[row["source_id"]]
        if set(row) != set(source) | {"source_quality", "source_verification"} or any(row[k] != v for k, v in source.items()):
            raise MetadataError("BTXRD quality index altered original annotation values")
        verification = row["source_verification"]
        if not isinstance(verification, dict) or verification.get("table_labels_verified") is not True or not isinstance(verification.get("issues"), list):
            raise MetadataError("BTXRD quality source verification is invalid")
        # Reproduce the existing gate's recorded engineering failures, without
        # repeating image decoding or treating them as medical judgments.
        candidate = json.loads(json.dumps(source))
        if verification["issues"]:
            candidate["validation_status"] = "quarantined"
            candidate["validation_errors"] = [*source.get("validation_errors", []), *verification["issues"]]
            if any(i.startswith("Image decode/format check failed:") for i in verification["issues"]) and candidate.get("image"):
                candidate["image"]["valid"] = False
        checked.append(candidate)
    recomputed = evaluate_rows(checked)
    if any(keyed[r["source_id"]]["source_quality"] != r["source_quality"] for r in recomputed["decisions"]):
        raise MetadataError("BTXRD saved quality decisions differ from metadata gate")
    for status, name in [("eligible", "eligible.jsonl"), ("duplicate", "duplicates.jsonl"), ("quarantined", "quarantine.jsonl")]:
        if _keyed(_rows(data[name])) != {key: row for key, row in keyed.items() if row["source_quality"]["status"] == status}:
            raise MetadataError("BTXRD quality partition mismatch")
    counts = dict(Counter(r["source_quality"]["status"] for r in rows))
    if report.get("status_counts") != counts or report.get("total_rows") != len(rows):
        raise MetadataError("BTXRD report counts disagree with verified index")
    if _rows(data["duplicate_groups.jsonl"]) != recomputed["duplicate_groups"] or report.get("source_corpus") != source_ref:
        raise MetadataError("BTXRD duplicate groups or parent provenance differ")
    for key, value in recomputed["report"].items():
        if key != "limitations" and report.get(key) != value:
            raise MetadataError("BTXRD report differs from recomputed metadata gate")
    result = _base("btxrd", "figshare 27865398 v1; btxrd-quality-index-1", "btxrd:figshare:27865398:v1:dataset")
    result.update(execution_status="complete", images=len(rows), eligible_images=counts.get("eligible", 0),
        source_quality_counts=counts, patients=None, cases=None, examinations=None,
        license="cc-by-4.0" if {r.get("license") for r in rows} == {"cc-by-4.0"} else None,
        index_manifest_sha256=file_hashes(index / "manifest.json")["sha256"],
        source_corpus=source_ref,
        validation_scope="index/parent manifest, original annotation/XLSX metadata, full saved cohort gate and partition checks; original image bytes/pixels not reverified in this metadata audit",
        count_semantics="source image rows; 3638 is historical quality-eligible image count, not patients or clinical SFT",
        blockers=["patient and examination identity unavailable", "source category labels are not independently validated medical diagnoses", "single XR source cannot establish paired multimodal clinical supervision"],
        task_tiers={"clinical_main": "blocked_unknown_patient_identity", "paired_subset": "not_supported", "auxiliary": "source_labels_metadata_candidate"})
    write_json(output / "btxrd-index-audit.json", result)
    return result


def _continuation_snapshot(parent, config):
    """Pure-read verification under the parent run lock; never rewrites its log."""
    path = parent / "invocation.json"
    invocation = read_json(path)
    request = {k: v for k, v in invocation.items() if k != "fingerprint"}
    if (invocation.get("fingerprint") != digest(request)
            or invocation.get("audit_version") not in {"bone-source-feasibility-1", AUDIT_VERSION}
            or invocation.get("config") != config.model_dump(mode="json")):
        raise MetadataError("continuation parent invocation/configuration is invalid")
    verifier = MetadataFetcher(parent / "http", max_bytes=config.max_download_bytes,
        max_attempts=config.max_http_attempts, retries=config.retries, timeout=config.timeout_seconds, read_only=True)
    try:
        for entry in verifier.state["cache"].values():
            verifier.download(entry["url"], max_bytes=entry["hashes"]["bytes"],
                expected_sha256=entry["hashes"]["sha256"], expected_md5=entry["hashes"]["md5"],
                expected_size=entry["hashes"]["bytes"])
        files = {}
        for item in sorted((parent / "http").iterdir()):
            if item.is_symlink() or not item.is_file():
                raise MetadataError("continuation HTTP state contains non-regular files")
            if item.name not in {"ledger.json", "journal.jsonl"} and not re.fullmatch(r"[a-f0-9]{64}\.(?:bin|part)", item.name):
                raise MetadataError("continuation HTTP state has an unsupported artifact")
            files[item.name] = file_hashes(item)
        return {"version": "bone-metadata-continuation-1", "parent_run": str(parent),
            "parent_invocation_sha256": file_hashes(path)["sha256"], "parent_fingerprint": invocation["fingerprint"],
            "parent_implementation_sha256": invocation["implementation_sha256"],
            "parent_config_binding": {k: invocation[k] for k in ("btxrd_index_binding", "development_input_sha256") if k in invocation},
            "http_files": files, "inherited_budget": verifier.stats,
            "semantics": "same cumulative phase budget and original cache; new parser/network implementation, not fresh acquisition budget"}
    finally:
        verifier.close()


def _verify_inherited_prefix(parent, output, continuation):
    original = (parent / "http/journal.jsonl").read_bytes()
    actual = (output / "http/journal.jsonl").read_bytes()
    if not actual.startswith(original):
        raise MetadataError("continuation lost the inherited budget journal prefix")
    for name, receipt in continuation["http_files"].items():
        if name.endswith(".bin"):
            path = output / "http" / name
            if path.is_symlink() or not path.is_file() or file_hashes(path) != receipt:
                raise MetadataError("continuation changed an inherited completed cache")


def audit_bone_sources(config: BoneSourceAuditConfig, output: Path, resume: bool = False, *, transport=None,
                      continue_from: Path | None = None) -> dict:
    """Return/record a source matrix; complete means audit execution, never SFT readiness."""
    from .source_reservations import development_document_inputs, write_candidate_reservations
    config = BoneSourceAuditConfig.model_validate(config.model_dump(mode="json"))
    output = Path(output).resolve()
    if output.exists() and not (output / "invocation.json").exists() and any(output.iterdir()):
        raise MetadataError("fresh source audit requires an empty output directory")
    request = {"audit_version": AUDIT_VERSION, "config": config.model_dump(mode="json"),
               "implementation_sha256": {p.name: file_hashes(p)["sha256"] for p in
                    (Path(__file__), Path(__file__).with_name("bone_audit_network.py"),
                     Path(__file__).with_name("source_reservations.py"))},
               "development_input_sha256": development_document_inputs(config.development_release_root)[1]}
    if "btxrd" in config.sources:
        manifest_path = config.btxrd_index.resolve(strict=True) / "manifest.json"
        request["btxrd_index_binding"] = {"manifest_sha256": file_hashes(manifest_path)["sha256"],
            "source_corpus": read_json(manifest_path).get("source_corpus")}
    parent = Path(continue_from).resolve(strict=True) if continue_from is not None else None
    if parent and (output == parent or output.is_relative_to(parent) or parent.is_relative_to(output)):
        raise MetadataError("continuation output and parent must be separate non-nested directories")
    with (RunLock(parent) if parent else nullcontext()), RunLock(output):
        continuation = _continuation_snapshot(parent, config) if parent else None
        if continuation:
            binding = {k: request[k] for k in ("btxrd_index_binding", "development_input_sha256") if k in request}
            if continuation["parent_config_binding"] != binding:
                raise MetadataError("continuation local source/development binding changed")
            request["continuation"] = continuation
        fingerprint = digest(request)
        invocation = output / "invocation.json"
        if invocation.exists():
            if not resume or read_json(invocation) != request | {"fingerprint": fingerprint}:
                raise MetadataError("source audit resume requires the original configuration and implementation")
            if not (output / "http/journal.jsonl").exists():
                raise MetadataError("source audit cannot reset its missing HTTP budget journal")
        else:
            if continuation:
                staging = output / ".http-inherit-staging"
                staging.mkdir()
                for name, receipt in continuation["http_files"].items():
                    shutil.copyfile(parent / "http" / name, staging / name)
                    if file_hashes(staging / name) != receipt:
                        raise MetadataError("continuation HTTP artifact changed while copying")
                staging.replace(output / "http")
            write_json(invocation, request | {"fingerprint": fingerprint})
        if continuation:
            _verify_inherited_prefix(parent, output, continuation)
            write_json(output / "continuation.json", continuation)
        fetcher = MetadataFetcher(output / "http", max_bytes=config.max_download_bytes,
            max_attempts=config.max_http_attempts, retries=config.retries, timeout=config.timeout_seconds, transport=transport)
        results = []
        try:
            if continuation and any(fetcher.stats[k] < continuation["inherited_budget"][k]
                    for k in ("http_attempts", "received_bytes", "unknown_transfer_charge", "accounted_bytes")):
                raise MetadataError("continuation cumulative budget cannot rewind")
            for source in config.sources:
                try:
                    row = (_eay131(fetcher, output) if source == "eay131" else _multicare(fetcher, output)
                           if source == "multicare" else _btxrd(config.btxrd_index, output))
                except MetadataFetchError as exc:
                    row = _base(source, "pinned release", source)
                    row.update(execution_status="partial", reason=str(exc))
                except MetadataBudget as exc:
                    row = _base(source, "pinned release", source)
                    row.update(execution_status="partial", reason=str(exc))
                    results.append(row)
                    for remaining in config.sources[len(results):]:
                        skipped = _base(remaining, "pinned release", remaining)
                        skipped.update(execution_status="partial", reason="phase metadata budget exhausted")
                        results.append(skipped)
                    break
                results.append(row)
            reservations = write_candidate_reservations(output, development_release_root=config.development_release_root)
            if reservations["input_file_sha256"] != request["development_input_sha256"]:
                raise MetadataError("development source bindings changed during audit")
            btxrd_result = next((r for r in results if r["source"] == "btxrd" and r["execution_status"] == "complete"), None)
            if btxrd_result and btxrd_result["index_manifest_sha256"] != request["btxrd_index_binding"]["manifest_sha256"]:
                raise MetadataError("BTXRD manifest changed during audit")
            report = {"audit_version": AUDIT_VERSION, "status": "complete" if all(r["execution_status"] == "complete" for r in results) else "partial",
                "status_semantics": "audit execution completeness only; no production or clinical readiness claim",
                "config_fingerprint": fingerprint, "sources": results, "budget": fetcher.stats,
                "metadata_candidates_only": True, "generation_ready": False, "image_downloads": 0,
                "candidate_reservations": reservations,
                "continuation": {"parent_run": str(parent), "inherited_budget": continuation["inherited_budget"]} if continuation else None,
                "model_calls": 0, "training_started": False,
                "limitations": ["Patient, publication-local case, study and image counts are distinct units.",
                    "Source labels, captions and UID relationships are not independent medical truth.",
                    "No source is approved for production merely because this metadata audit completes."]}
            write_json(output / "report.json", report)
            artifacts = {}
            for path in sorted(output.rglob("*")):
                if path.is_symlink():
                    raise MetadataError("audit artifacts must not be symlinks")
                if path.is_file() and path.name not in {".run.lock", "manifest.json"} and not path.name.endswith(".tmp"):
                    artifacts[path.relative_to(output).as_posix()] = file_hashes(path)
            manifest = {"audit_version": AUDIT_VERSION, "config_fingerprint": fingerprint,
                "status": report["status"], "artifacts": artifacts, "network_budget": report["budget"],
                "scope": "metadata_only_feasibility_and_candidate_reservations_not_training_data"}
            write_json(output / "manifest.json", manifest | {"manifest_sha256": digest(manifest)})
            return report
        finally:
            fetcher.close()
