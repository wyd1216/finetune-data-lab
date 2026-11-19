"""Pinned, original BTXRD v1 radiographs and source annotations.

The release has no reliable patient identifier or official split in its table.
All its rows therefore share one source group. Source diagnosis/class labels
are preserved as reference annotations, never promoted to visible findings.
Only the documented XLSX schema in the original Figshare archive is supported;
no spreadsheet engine, macros, external links or downloaded code are executed.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import stat
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from PIL import Image

from .models import EvidenceRecord, Settings, TaskSpec
from .network import DownloadLimit, FetchError, Fetcher
from .quality import inspect_image_bytes
from .storage import write_json

BTXRD_POLICY_VERSION = "btxrd-original-v1-2"
METADATA_URL = "https://api.figshare.com/v2/articles/27865398/versions/1"
DOWNLOAD_URL = "https://ndownloader.figshare.com/files/50653575"
PUBLIC_URL = "https://doi.org/10.6084/m9.figshare.27865398.v1"
TABLE_MEMBER = "BTXRD/dataset.xlsx"
GROUP_ID = "btxrd:figshare:27865398:v1:dataset"
ANATOMY = ("hand", "ulna", "radius", "humerus", "foot", "tibia", "fibula", "femur", "hip bone",
           "ankle-joint", "knee-joint", "hip-joint", "wrist-joint", "elbow-joint", "shoulder-joint")
DIAGNOSES = ("osteochondroma", "multiple osteochondromas", "simple bone cyst", "giant cell tumor",
            "osteofibroma", "synovial osteochondroma", "other bt", "osteosarcoma", "other mt")
REGIONS = ("upper limb", "lower limb", "pelvis")
VIEWS = ("frontal", "lateral", "oblique")
COLUMNS = ("image_id", "center", "age", "gender", *ANATOMY, "tumor", "benign", "malignant",
           *DIAGNOSES, *REGIONS, *VIEWS)
_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


@dataclass(frozen=True)
class _ReleasePin:
    size: int = 840474929
    md5: str = "59132a5036d030580ccade8add8f13df"


_PIN = _ReleasePin()


def _immutable_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FetchError(f"Immutable BTXRD source changed: {path.name}")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    temporary.replace(path)


def _immutable_json(path: Path, payload: dict) -> None:
    _immutable_bytes(path, (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode())


def _hash_file(path: Path) -> tuple[int, str, str]:
    sha, md5, size = hashlib.sha256(), hashlib.md5(), 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            size += len(chunk)
            sha.update(chunk)
            md5.update(chunk)
    return size, md5.hexdigest(), sha.hexdigest()


def _safe_members(archive: zipfile.ZipFile, *, max_total: int = 1_200_000_000,
                  max_file: int = 20_000_000, max_count: int = 10000) -> dict[str, zipfile.ZipInfo]:
    result: dict[str, zipfile.ZipInfo] = {}
    total = 0
    for item in archive.infolist():
        name = item.filename
        path = PurePosixPath(name)
        if (not name or name.startswith("/") or "\\" in name or "\x00" in name or
                any(part in ("", ".", "..") for part in name.rstrip("/").split("/")) or
                ":" in name or name in result):
            raise FetchError("Unsafe or duplicate ZIP member")
        mode = item.external_attr >> 16
        if stat.S_ISLNK(mode) or (stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR)):
            raise FetchError("ZIP member is not a regular file/directory")
        if item.flag_bits & 1 or item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise FetchError("Encrypted/unsupported ZIP member")
        if item.file_size > max_file or item.file_size > max(1, item.compress_size) * 200:
            raise FetchError("ZIP member exceeds decompression limits")
        total += item.file_size
        if total > max_total or len(result) >= max_count:
            raise FetchError("ZIP archive exceeds bounded extraction limits")
        result[str(path) + ("/" if item.is_dir() else "")] = item
    return result


def _xml(payload: bytes) -> ET.Element:
    if b"<!DOCTYPE" in payload.upper() or b"<!ENTITY" in payload.upper():
        raise FetchError("XLSX XML declarations/entities are unsupported")
    try:
        return ET.fromstring(payload)
    except ET.ParseError as exc:
        raise FetchError("Malformed XLSX XML") from exc


def _column_index(reference: str) -> int:
    match = re.fullmatch(r"([A-Z]{1,3})[1-9][0-9]*", reference)
    if not match:
        raise FetchError("Invalid spreadsheet cell reference")
    result = 0
    for letter in match[1]:
        result = result * 26 + ord(letter) - ord("A") + 1
    return result - 1


def _table_rows(payload: bytes) -> list[tuple[int, dict[str, str]]]:
    """Read literal values from the known first sheet, preserving source strings."""
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as workbook:
            members = _safe_members(workbook, max_total=32_000_000, max_file=16_000_000, max_count=100)
            strings = []
            if "xl/sharedStrings.xml" in members:
                strings = ["".join(node.itertext()) for node in
                           _xml(workbook.read(members["xl/sharedStrings.xml"])).findall(_NS + "si")]
            sheet = "xl/worksheets/sheet1.xml"
            if sheet not in members:
                raise FetchError("BTXRD XLSX requires the original first worksheet")
            element = _xml(workbook.read(members[sheet]))
            rows: list[tuple[int, list[str]]] = []
            last_row = 0
            for node in element.findall(_NS + "sheetData/" + _NS + "row"):
                number = int(node.get("r", "0"))
                if number <= last_row or number > 20000:
                    raise FetchError("Invalid spreadsheet row order/limit")
                last_row = number
                values: dict[int, str] = {}
                for cell in node.findall(_NS + "c"):
                    reference = cell.get("r", "")
                    index = _column_index(reference)
                    if index >= len(COLUMNS) or index in values or int(re.search(r"[0-9]+$", reference)[0]) != number:
                        raise FetchError("Unsupported/duplicate spreadsheet cell")
                    if cell.find(_NS + "f") is not None:
                        raise FetchError("Formulas are unsupported in original annotation cells")
                    value = cell.find(_NS + "v")
                    text = value.text or "" if value is not None else ""
                    kind = cell.get("t", "n")
                    if kind == "s":
                        si = int(text)
                        if si < 0 or si >= len(strings):
                            raise FetchError("Invalid spreadsheet shared string")
                        text = strings[si]
                    elif kind == "inlineStr":
                        text = "".join(cell.find(_NS + "is").itertext())
                    elif kind not in ("n", "str"):
                        raise FetchError("Unsupported spreadsheet cell type")
                    values[index] = text
                rows.append((number, [values.get(index, "") for index in range(len(COLUMNS))]))
            if not rows or tuple(rows[0][1]) != COLUMNS:
                raise FetchError("BTXRD original annotation schema mismatch")
            return [(number, dict(zip(COLUMNS, row, strict=True))) for number, row in rows[1:]
                    if any(row)]
    except (zipfile.BadZipFile, KeyError, ValueError, TypeError, AttributeError) as exc:
        raise FetchError("Invalid or unsupported BTXRD XLSX") from exc


def _class_name(row: dict[str, str]) -> str:
    if not re.fullmatch(r"IMG[0-9]{6}\.(?:jpeg|jpg)", row["image_id"]):
        raise FetchError("Invalid original image_id")
    for column in COLUMNS[4:]:
        if row[column] not in ("0", "1"):
            raise FetchError(f"Nonbinary original annotation: {column}")
    tumor, benign, malignant = (int(row[key]) for key in ("tumor", "benign", "malignant"))
    if benign + malignant != tumor or (not tumor and any(row[key] == "1" for key in DIAGNOSES)):
        raise FetchError("Conflicting original tumor class annotations")
    if not any(row[key] == "1" for key in VIEWS):
        raise FetchError("Original projection annotation is missing")
    return "malignant" if malignant else "benign" if benign else "normal"


def _balanced(rows: list[tuple[int, dict[str, str]]], seed: int):
    buckets: dict[str, list] = defaultdict(list)
    for row in rows:
        buckets[_class_name(row[1])].append(row)
    ordered = {name: deque(sorted(values, key=lambda item: hashlib.sha256(
        f"{BTXRD_POLICY_VERSION}:{seed}:{item[1]['image_id']}".encode()).hexdigest()))
        for name, values in buckets.items()}
    while any(ordered.values()):
        for name in ("malignant", "benign", "normal"):
            if ordered.get(name):
                yield ordered[name].popleft()


def _evidence(row: dict[str, str]) -> str:
    selected = lambda names: [name for name in names if row[name] == "1"]
    annotations = {"tumor": row["tumor"], "benign": row["benign"], "malignant": row["malignant"],
                   "diagnostic_category_labels": selected(DIAGNOSES), "anatomy_labels": selected(ANATOMY),
                   "body_region_labels": selected(REGIONS), "projection_labels": selected(VIEWS)}
    return ("BTXRD original source annotations for radiograph " + row["image_id"] + ".\n"
            "The values below are the dataset authors' reference labels, not a radiology report or "
            "an independently confirmed diagnosis from this image. They do not establish that a "
            "histological subtype, malignancy, or any unlisted finding is visually identifiable. "
            "Zero denotes an unselected source label, not absence of every other abnormality.\n"
            + json.dumps(annotations, ensure_ascii=False, sort_keys=True))


def _checked_metadata(metadata: dict, settings: Settings) -> dict:
    from .sources import normalize_license
    if metadata.get("id") != 27865398 or metadata.get("version") != 1:
        raise FetchError("BTXRD original release identity/version mismatch")
    license_name = normalize_license(metadata.get("license", {}).get("url", ""))
    if license_name != "cc-by-4.0" or license_name not in {
            normalize_license(item) for item in settings.sources.allowed_licenses}:
        raise FetchError("BTXRD license_not_allowed: original CC BY 4.0 required")
    matches = [item for item in metadata.get("files", []) if item.get("id") == 50653575]
    if len(matches) != 1:
        raise FetchError("BTXRD pinned original file is missing/ambiguous")
    file = matches[0]
    if (file.get("name") != "BTXRD.zip" or file.get("size") != _PIN.size or
            file.get("computed_md5") != _PIN.md5 or file.get("is_link_only") or
            file.get("download_url") != DOWNLOAD_URL):
        raise FetchError("BTXRD original archive metadata mismatch")
    return file


def _archive_quality(archive: zipfile.ZipFile, members: dict, rows: list,
                     archive_sha: str, table_sha: str) -> dict:
    """Check every original row before task filtering or the sampling quota.

    A conflicting duplicate outside the requested sample still invalidates its
    partner. Invalid annotation rows participate whenever their pixels decode.
    The bounded original archive is scanned without extracting another corpus.
    """
    from .btxrd_quality import evaluate_rows
    image_counts = Counter(row["image_id"] for _, row in rows)
    observations = []
    for number, row in rows:
        image_id = row["image_id"]
        errors = []
        category = None
        try:
            category = _class_name(row)
        except FetchError as exc:
            errors.append(str(exc))
        if image_counts[image_id] > 1:
            errors.append("Duplicate image_id in original annotations")
        member = "BTXRD/images/" + image_id
        image = None
        region = None
        if re.fullmatch(r"IMG[0-9]{6}\.(?:jpeg|jpg)", image_id) and member in members:
            raw = archive.read(members[member])
            info = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
            valid = False
            try:
                info = inspect_image_bytes(raw)
                if info["format"] != "JPEG":
                    raise ValueError("BTXRD original member is not JPEG")
                valid = True
            except (ValueError, OSError, Image.DecompressionBombError) as exc:
                errors.append(str(exc))
            image = {"archive_member": member, "integrity": info, "valid": valid}
            annotation = "BTXRD/Annotations/" + PurePosixPath(image_id).stem + ".json"
            if annotation in members:
                annotation_bytes = archive.read(members[annotation])
                region = {"archive_member": annotation,
                          "sha256": hashlib.sha256(annotation_bytes).hexdigest()}
                try:
                    obj = json.loads(annotation_bytes)
                    if (not valid or obj.get("imagePath") != image_id or
                            (obj.get("imageWidth"), obj.get("imageHeight")) !=
                            (info.get("width"), info.get("height")) or
                            not isinstance(obj.get("shapes"), list)):
                        raise ValueError("Original region annotation/image pairing mismatch")
                    region["pairing_valid"] = True
                except (ValueError, TypeError, AttributeError) as exc:
                    region["pairing_valid"] = False
                    errors.append(str(exc))
            elif row.get("tumor") == "1":
                errors.append("Original tumor row is missing its region annotation")
        else:
            errors.append("Original annotation has no exactly paired image")
        observations.append({
            "source_id": f"figshare:27865398:v1:{image_id}", "image_id": image_id,
            "table_row": number, "table_sheet": "sheet1", "table_archive_member": TABLE_MEMBER,
            "table_sha256": table_sha, "archive_sha256": archive_sha,
            "original_labels": row, "source_class": category, "image": image,
            "region_annotation": region, "source_group": GROUP_ID, "patient_id": None,
            "split": None, "validation_status": "quarantined" if errors else "source_structure_valid",
            "validation_errors": errors})
    return evaluate_rows(observations)


def btxrd_records(task: TaskSpec, settings: Settings, root: Path, fetcher: Fetcher,
                  issues: list[dict], candidate_limit: int) -> list[EvidenceRecord]:
    """Collect one supported original source; max_records bounds its sampled rows.

    candidate_limit counts source candidates, as it does for HF/PMC. No remote
    discovery fallback or mirrored dataset is accepted by this pinned adapter.
    The caller handles DownloadLimit consistently with its other connectors.
    """
    from .sources import _issue, _matches_task, _store_image
    if candidate_limit < 1:
        return []
    records: list[EvidenceRecord] = []
    source_root = root / "btxrd-v1"
    try:
        metadata = fetcher.json(METADATA_URL, max_bytes=1_000_000)
        if not isinstance(metadata, dict):
            raise FetchError("BTXRD metadata must be an object")
        _checked_metadata(metadata, settings)  # License and release checks precede archive download.
        _immutable_json(source_root / "figshare_metadata.json", metadata)
        archive_path = fetcher.download(DOWNLOAD_URL, source_root / "BTXRD.zip", max_bytes=_PIN.size,
                                       expected_size=_PIN.size, expected_md5=_PIN.md5)
        size, md5, archive_sha = _hash_file(archive_path)
        if size != _PIN.size or md5 != _PIN.md5:
            raise FetchError("BTXRD original archive size/MD5 mismatch")
        _immutable_json(source_root / "archive_checksums.json", {
            "url": DOWNLOAD_URL, "bytes": size, "md5": md5, "sha256": archive_sha,
            "md5_reference": "Figshare original file computed_md5", "sha256_reference": "computed locally"})
        with zipfile.ZipFile(archive_path) as archive:
            members = _safe_members(archive)
            if TABLE_MEMBER not in members:
                raise FetchError("BTXRD original annotation workbook is missing")
            table = archive.read(members[TABLE_MEMBER])
            _immutable_bytes(source_root / "dataset.xlsx", table)
            table_sha = hashlib.sha256(table).hexdigest()
            rows = _table_rows(table)
            quality = _archive_quality(archive, members, rows, archive_sha, table_sha)
            quality_root = source_root / "quality"
            for name, value in quality.items():
                write_json(quality_root / f"{name}.json", value)
            report_sha = hashlib.sha256((quality_root / "report.json").read_bytes()).hexdigest()
            decisions_sha = hashlib.sha256((quality_root / "decisions.json").read_bytes()).hexdigest()
            eligible = {}
            for decision in quality["decisions"]:
                gate = decision["source_quality"]
                if gate["status"] == "eligible":
                    eligible[decision["source_id"]] = decision
                else:
                    _issue(issues, "btxrd", decision["source_id"], "source_quality_" + gate["status"],
                           json.dumps({"table_row": decision["table_row"], **gate}, ensure_ascii=False, sort_keys=True))
            valid = [(item["table_row"], item["original_labels"]) for item in eligible.values()]
            selected_counts: Counter = Counter()
            for number, row in _balanced(valid, settings.seed):
                if len(records) >= settings.sources.max_records:
                    break
                image_id = row["image_id"]
                source_id = f"figshare:27865398:v1:{image_id}"
                try:
                    evidence = _evidence(row)
                    if not _matches_task(evidence, task):
                        _issue(issues, "btxrd", source_id, "task_terms_filtered")
                        continue
                    member = "BTXRD/images/" + image_id
                    if member not in members:
                        raise FetchError("Original annotation has no exactly paired image")
                    image_bytes = archive.read(members[member])
                    image_provenance: list[dict] = []
                    image = _store_image(image_bytes, root, image_provenance)
                    with Image.open(io.BytesIO(image_bytes)) as decoded:
                        dimensions = (decoded.width, decoded.height)
                        if decoded.format != "JPEG":
                            raise FetchError("BTXRD original member is not JPEG")
                    annotation = "BTXRD/Annotations/" + PurePosixPath(image_id).stem + ".json"
                    annotation_meta: dict = {}
                    if annotation in members:
                        raw_annotation = archive.read(members[annotation])
                        obj = json.loads(raw_annotation)
                        if (obj.get("imagePath") != image_id or
                                (obj.get("imageWidth"), obj.get("imageHeight")) != dimensions):
                            raise FetchError("Original region annotation/image pairing mismatch")
                        destination = source_root / "annotations" / PurePosixPath(annotation).name
                        _immutable_bytes(destination, raw_annotation)
                        annotation_meta = {"archive_member": annotation, "path": str(destination.resolve()),
                                           "sha256": hashlib.sha256(raw_annotation).hexdigest(),
                                           "use": "preserved original; geometry not used as QA supervision"}
                    row_sha = hashlib.sha256(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                                       separators=(",", ":")).encode()).hexdigest()
                    records.append(EvidenceRecord(
                        id="btxrd-" + hashlib.sha256(source_id.encode()).hexdigest()[:24],
                        source="btxrd", source_id=source_id, url=PUBLIC_URL, license="cc-by-4.0",
                        evidence=evidence, images=[image], group_id=GROUP_ID,
                        metadata={"dataset": "BTXRD", "dataset_revision": "figshare:27865398:v1",
                                  "source_policy_version": BTXRD_POLICY_VERSION,
                                  "source_quality": eligible[source_id]["source_quality"],
                                  "source_quality_report_sha256": report_sha,
                                  "source_quality_decisions_sha256": decisions_sha,
                                  "global_document_keys": ["doi:10.6084/m9.figshare.27865398",
                                                           "doi:10.6084/m9.figshare.27865398.v1",
                                                           "doi:10.1038/s41597-024-04311-y",
                                                           "pmcid:PMC11739492"],
                                  "original_annotation": "original structured dataset labels",
                                  "original_labels": row, "original_labels_sha256": row_sha,
                                  "annotation_class": _class_name(row),
                                  "source_label_semantics": "reference labels; not visually confirmed findings",
                                  "patient_identity_available": False, "original_split": None,
                                  "isolation_granularity": "dataset (patient identity unavailable)",
                                  "source_isolation_granularity": "dataset (patient identity unavailable)",
                                  "grouping_reason": "multiple views may share patients; no reliable patient ID",
                                  "archive_path": str(archive_path.resolve()), "archive_sha256": archive_sha,
                                  "archive_md5": md5, "archive_member": member, "download_url": DOWNLOAD_URL,
                                  "table_path": str((source_root / "dataset.xlsx").resolve()),
                                  "table_archive_member": TABLE_MEMBER, "table_sha256": table_sha,
                                  "table_sheet": "sheet1", "table_row": number,
                                  "image_provenance": image_provenance, "region_annotation": annotation_meta,
                                  "selection_policy": "full-source quality gate, then seeded round-robin original classes",
                                  "selection_seed": settings.seed}))
                    selected_counts[_class_name(row)] += 1
                except (FetchError, ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
                    _issue(issues, "btxrd", source_id, "unsupported_or_invalid_row", str(exc))
            # Derived accounting, distinct from immutable source bytes.
            write_json(source_root / "selection_report.json", {
                "source_policy_version": BTXRD_POLICY_VERSION, "original_rows": len(rows),
                "preselection_quality": quality["report"],
                "source_quality_report_sha256": report_sha,
                "source_quality_decisions_sha256": decisions_sha,
                "valid_original_rows": len(valid), "class_counts": dict(Counter(_class_name(row) for _, row in valid)),
                "selected_records": len(records), "selected_class_counts": dict(selected_counts),
                "patient_level_split_available": False, "official_split_available": False,
                "isolation_granularity": "dataset", "requested_max_records": settings.sources.max_records,
                "selection_seed": settings.seed})
    except DownloadLimit:
        raise
    except (FetchError, zipfile.BadZipFile, ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
        _issue(issues, "btxrd", "figshare:27865398:v1", "source_failed", str(exc))
    return records
