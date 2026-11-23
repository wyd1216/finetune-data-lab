"""Build a Chinese PET/CT bone metastasis RRG subset from pinned Zenodo records."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile
import time
import xml.etree.ElementTree as ET
from zlib import crc32
from zipfile import BadZipFile, ZipFile

import httpx

from finetune_data_lab.storage import RunLock, append_event, digest, read_json, write_json


NAME = "petwb-bone-rrg-v1"
IMAGES_RECORD = 18670487
REPORTS_RECORD = 19649618
ARCHIVE_SIZE = 39_860_525_050
ARCHIVE_INDEX_SHA256 = "01e53b69f9e76a7e4cb1f6c2bed96b9662a54813a0136a868d14d237831e11b9"
LICENSE = "CC-BY-4.0"
ZENODO = "https://zenodo.org"
CHUNK = 1 << 20
PROMPT = "请根据本次全身 FDG PET 和 CT 检查，生成中文影像报告，包含影像所见和印象。"
BONE = re.compile(r"骨(?:质|骼)?转移")
UNCERTAIN = re.compile(r"待排|不除外|不能除外|可能|疑似|疑为|考虑|未见|无明确|否认|病史|既往")
PRIOR = re.compile(r"较前|较上次|前次检查|与前片|比前|老片|前次PET|前次CT|上次检查", re.I)
MEMBER = re.compile(
    r"sub-(\d{6}-\d{6})/ses-01/(anat|pet)/sub-\1_ses-01_(ct|pet)\.(nii\.gz|json)"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def get_small(url, path, limit, md5=None, *, offline=False):
    if not path.exists():
        require(not offline, f"Required source metadata missing from cache: {path.name}")
        with httpx.stream("GET", url, follow_redirects=True, timeout=30) as response:
            response.raise_for_status()
            content = bytearray()
            for chunk in response.iter_bytes(chunk_size=64 * 1024):
                content.extend(chunk)
                require(len(content) <= limit, "Source table exceeded its expected byte count")
        if md5:
            require(hashlib.md5(content).hexdigest() == md5, "Source table MD5 mismatch")
        temp = path.with_suffix(".part")
        temp.write_bytes(content)
        temp.replace(path)
    content = path.read_bytes()
    require(len(content) <= limit, "Cached table exceeded its expected byte count")
    if md5:
        require(hashlib.md5(content).hexdigest() == md5, "Cached table MD5 mismatch")
    return content


def catalogs(work, *, offline=False):
    source = {}
    files = {}
    for record in (IMAGES_RECORD, REPORTS_RECORD):
        raw = get_small(f"{ZENODO}/api/records/{record}", work / f"{record}.json", 1_000_000, offline=offline)
        doc = json.loads(raw)
        license_id = doc["metadata"]["license"]["id"]
        require(doc["id"] == record and license_id.lower() == LICENSE.lower(), "Unexpected record or license")
        source[str(record)] = {
            "doi": doc["doi"], "url": f"{ZENODO}/records/{record}", "license": LICENSE,
            "creators": [creator["name"] for creator in doc["metadata"]["creators"]],
        }
        for entry in doc["files"]:
            files[entry["key"]] = {**entry, "record": record}
    return source, files


def table(work, files, name, *, offline=False):
    entry = files[name]
    md5 = entry["checksum"].removeprefix("md5:")
    url = f"{ZENODO}/api/records/{entry['record']}/files/{name}/content"
    return get_small(url, work / name, entry["size"], md5, offline=offline)


def read_reports(raw):
    with ZipFile(io.BytesIO(raw)) as book:
        strings = []
        if "xl/sharedStrings.xml" in book.namelist():
            doc = ET.fromstring(book.read("xl/sharedStrings.xml"))
            strings = ["".join(node.text or "" for node in row.findall(".//{*}t")) for row in doc]
        doc = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
        rows = []
        for row in doc.findall(".//{*}sheetData/{*}row"):
            values = {}
            for cell in row.findall("{*}c"):
                column = re.sub(r"\d", "", cell.get("r"))
                value = cell.findtext("{*}v") or ""
                if cell.get("t") == "s":
                    value = strings[int(value)]
                elif cell.get("t") == "inlineStr":
                    value = "".join(node.text or "" for node in cell.findall(".//{*}t"))
                values[column] = value
            if any(values.values()):
                rows.append(values)
    require(rows[0] == {"A": "影像号", "B": "影像描述", "C": "报告诊断"}, "Unexpected Chinese report schema")
    reports = {}
    for row in rows[1:]:
        identifier = row["A"]
        require(re.fullmatch(r"\d{6}-\d{6}", identifier) and identifier not in reports, "Invalid report key")
        reports[identifier] = (row["B"], row["C"])
    return reports


def acquire_range(start, size, out, attempt=0):
    end = start + size - 1
    require(0 <= start <= end < ARCHIVE_SIZE and size <= 256 * CHUNK, "Invalid range or size")
    path = (
        f"/records/{IMAGES_RECORD}/files/rawdata.zip"
        if attempt == 0 else f"/api/records/{IMAGES_RECORD}/files/rawdata.zip/content"
    )
    url = f"{ZENODO}{path}?download=1&range_start={start}&range_size={size}"
    header = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    with httpx.stream("GET", url, headers=header, follow_redirects=True, timeout=40) as response:
        response.raise_for_status()
        require(response.status_code == 206 and response.headers.get("content-range") ==
                f"bytes {start}-{end}/{ARCHIVE_SIZE}", "Server did not return the pinned exact range")
        require(response.headers.get("content-encoding", "identity") == "identity", "Encoded range")
        total = 0
        for chunk in response.iter_raw(chunk_size=CHUNK):
            total += len(chunk)
            require(total <= size, "Oversized HTTP body")
            out.write(chunk)
        require(total == size, "Truncated HTTP body")


class ZipView(io.RawIOBase):
    """Expose the central directory and, when present, one contiguous study."""

    def __init__(self, index, *, allow_fetch=False, window=None, start=0):
        self.index = index
        self.allow_fetch = allow_fetch
        self.window = window
        self.start = start
        self.position = 0

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_CUR:
            offset += self.position
        elif whence == io.SEEK_END:
            offset += ARCHIVE_SIZE
        if offset < 0:
            raise OSError("Negative ZIP offset")
        self.position = offset
        return offset

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def read(self, size=-1):
        offset = self.position
        available = max(ARCHIVE_SIZE - offset, 0)
        size = available if size < 0 else min(size, available)
        if not size:
            return b""
        key = offset, size
        if key in self.index:
            data = self.index[key]
        elif self.window is not None and offset >= self.start:
            self.window.seek(offset - self.start)
            data = self.window.read(size)
        else:
            require(self.allow_fetch and size <= CHUNK, "Unexpected read beyond archive metadata")
            stream = io.BytesIO()
            acquire_range(offset, size, stream)
            data = self.index[key] = stream.getvalue()
        self.position += len(data)
        return data


def archive_index(work, *, offline=False):
    folder = work / "archive-index"
    if not offline:
        folder.mkdir(exist_ok=True)
    index = {}
    for path in folder.glob("*.bin"):
        start, size = map(int, path.stem.split("-"))
        data = path.read_bytes()
        require(len(data) == size and size <= CHUNK, "Invalid cached central directory range")
        index[start, size] = data
    with ZipFile(ZipView(index, allow_fetch=not offline)) as archive:
        entries = sorted(archive.infolist(), key=lambda entry: entry.header_offset)
        central_offset = archive.start_dir
    pin = digest([central_offset, [[e.filename, e.header_offset, e.file_size, e.compress_size, e.compress_type,
                                    e.CRC, e.flag_bits] for e in entries]])
    require(pin == ARCHIVE_INDEX_SHA256, "PETWB central directory differs from the frozen source index")
    for (start, size), data in index.items():
        path = folder / f"{start}-{size}.bin"
        if not offline and not path.exists():
            path.write_bytes(data)
    by_id = defaultdict(list)
    ends = {}
    for entry, next_entry in zip(entries, entries[1:] + [None]):
        ends[entry.filename] = central_offset if next_entry is None else next_entry.header_offset
        match = MEMBER.fullmatch(entry.filename)
        if match:
            group, folder, modality, suffix = match.groups()
            require((folder, modality) in {("anat", "ct"), ("pet", "pet")}, "Mismatched BIDS modality")
            by_id[group].append((f"{modality}.{suffix}", entry))
    require(all({name for name, _ in group} == {"ct.json", "ct.nii.gz", "pet.json", "pet.nii.gz"}
                and len(group) == 4 for group in by_id.values()), "Incomplete or duplicate image/sidecar pairs")
    return by_id, ends, index


def source_inputs(work, source_cache=None):
    where = source_cache if source_cache is not None else work
    offline = source_cache is not None
    source, files = catalogs(where, offline=offline)
    require(files["rawdata.zip"]["size"] == ARCHIVE_SIZE, "Source ZIP size changed")
    reports = read_reports(table(where, files, "report_zh.xlsx", offline=offline))
    metadata = list(csv.DictReader(io.StringIO(table(where, files, "meta_data.csv", offline=offline).decode("utf-8-sig"))))
    require(len(reports) == len(metadata) == 490 and set(reports) == {row["Image ID"] for row in metadata},
            "Report and metadata keys do not match")
    pairs, ends, index = archive_index(where, offline=offline)
    require(set(reports) == set(pairs), "Report and ZIP member keys do not match")
    return source, files, reports, pairs, ends, index


def volume_header(path):
    # Read the full gzip stream to check its CRC and verify the NIfTI voxel payload length.
    with gzip.open(path, "rb") as stream:
        header = stream.read(352)
        require(len(header) == 352 and header[344:348] == b"n+1\x00", "Expected single-file NIfTI-1")
        order = "<" if struct.unpack_from("<i", header)[0] == 348 else ">"
        require(struct.unpack_from(order + "i", header)[0] == 348, "Invalid NIfTI header size")
        ndim, *dims = struct.unpack_from(order + "8h", header, 40)
        datatype, bitpix = struct.unpack_from(order + "2h", header, 70)
        spacing = struct.unpack_from(order + "8f", header, 76)[1:4]
        offset = struct.unpack_from(order + "f", header, 108)[0]
        require(ndim in (3, 4) and all(n > 1 for n in dims[:3]) and
                (ndim == 3 or dims[3] == 1) and all(math.isfinite(n) and n > 0 for n in spacing),
                "Invalid 3D NIfTI geometry")
        require({2: 8, 4: 16, 8: 32, 16: 32, 64: 64, 256: 8, 512: 16, 768: 32}.get(datatype) == bitpix
                and math.isfinite(offset) and offset.is_integer() and offset >= 352, "Unsupported NIfTI layout")
        expected = int(offset) + math.prod(dims[:ndim]) * (bitpix // 8)
        require(expected <= 1 << 31, "Unexpected NIfTI size")
        actual = 352
        while data := stream.read(CHUNK):
            actual += len(data)
            require(actual <= expected, "NIfTI payload overrun")
        require(actual == expected, "NIfTI voxel payload truncated")
    return {"shape": dims[:3], "spacing": spacing, "datatype_code": datatype, "decoded_bytes": actual}


def verify_members(root, receipt, pairs):
    expected = {name: entry for name, entry in pairs}
    files = receipt["files"]
    require(set(files) == set(expected), "Receipt member set mismatch")
    for name, info in files.items():
        path = root / name
        entry = expected[name]
        require(entry.filename == info["source_member"] and receipt["study_id"] == root.name
                and info["zip_crc32"] == f"{entry.CRC:08x}" and path.stat().st_size == entry.file_size == info["bytes"],
                "Cached member does not match source study or directory entry")
        strong_hash, crc = hashlib.sha256(), 0
        with path.open("rb") as stream:
            while block := stream.read(CHUNK):
                strong_hash.update(block)
                crc = crc32(block, crc)
        require(crc == entry.CRC and strong_hash.hexdigest() == info["sha256"], "Member CRC32 or SHA256 mismatch")
    return receipt


def study_range(pairs, ends):
    low = min(entry.header_offset for _, entry in pairs)
    high = max(ends[entry.filename] for _, entry in pairs)
    compressed_bytes = sum(entry.compress_size for _, entry in pairs)
    require(compressed_bytes <= high - low <= compressed_bytes + 4096,
            "Study files are not a contiguous ZIP range")
    require(0 <= low < high <= ARCHIVE_SIZE and high - low <= 256 * CHUNK, "Invalid study range")
    return low, high


def fetch_study(study, pairs, ends, index, stage):
    out = stage / "studies" / study
    if out.exists():
        return verify_members(out, read_json(out / "receipt.json"), pairs)
    low, high = study_range(pairs, ends)
    spool = stage.parent / "ranges" / f"{study}-{low}-{high}.part"
    with spool.open("r+b" if spool.exists() else "w+b") as window:
        for attempt in range(2):
            resumed = window.seek(0, io.SEEK_END)
            require(resumed <= high - low, "Saved range prefix is oversized")
            if resumed == high - low:
                break
            try:
                acquire_range(low + resumed, high - low - resumed, window, attempt)
                break
            except (httpx.HTTPError, ValueError, OSError):
                window.flush()
                if attempt == 1:
                    raise
                time.sleep(2)
        window.flush()
        os.fsync(window.fileno())
        with tempfile.TemporaryDirectory(dir=stage.parent / "ranges") as tmp_name:
            tmp = Path(tmp_name)
            files = {}
            with ZipFile(ZipView(index, window=window, start=low)) as archive:
                for name, entry in pairs:
                    path = tmp / name
                    with archive.open(entry.filename) as member, path.open("wb") as destination:
                        shutil.copyfileobj(member, destination, CHUNK)
                    item = {"source_member": entry.filename, "zip_crc32": f"{entry.CRC:08x}",
                            "sha256": sha(path), "bytes": path.stat().st_size}
                    require(item["bytes"] == entry.file_size, "ZIP member length mismatch")
                    if name.endswith(".nii.gz"):
                        item["nifti"] = volume_header(path)
                    else:
                        require(isinstance(read_json(path), dict), "Non-object source sidecar")
                    files[name] = item
            receipt = {"study_id": study, "files": files, "range_bytes": high - low,
                       "range_attempts": attempt + 1}
            write_json(tmp / "receipt.json", receipt)
            tmp.rename(out)
    spool.unlink()
    return receipt


def quality(findings, impression):
    if not findings.strip() or not impression.strip():
        return "empty_report"
    clauses = re.split(r"[。；;\r\n]", impression)
    definite = any(BONE.search(clause) and not UNCERTAIN.search(clause) for clause in clauses)
    if not definite:
        return "indeterminate_bone_mention"
    if PRIOR.search(findings) or PRIOR.search(impression):
        return "prior_comparison"
    return "accepted"


def original_decisions(reports):
    return {key: quality(*report) for key, report in reports.items() if BONE.search(report[1])}


def frozen_split(candidates, parent=None):
    eligible = sorted((key for key, status in candidates.items() if status == "accepted"),
                      key=lambda key: digest([NAME, key]))
    holdout = len(eligible) // 10
    split = {key: ("test" if index < holdout else "validation" if index < 2 * holdout else "train")
             for index, key in enumerate(eligible)}
    if parent is not None:
        inherited = parent["split"]
        require(set(inherited) <= set(eligible), "Continuation lost an inherited eligible study")
        split = {key: inherited.get(key, "train") for key in eligible}
    return split


def acquisition_plan(candidates, pairs, ends, files, *, parent=None):
    split = frozen_split(candidates, parent)
    # Identical .nii.gz members necessarily have equal uncompressed ZIP length and CRC.
    # A match only requests the other original for SHA-256 verification.
    signatures = defaultdict(set)
    spans = {}
    for study in sorted(candidates):
        members = pairs[study]
        low, high = study_range(members, ends)
        spans[study] = high - low
        for name, member in members:
            if name.endswith(".nii.gz"):
                signatures[name, member.file_size, member.CRC].add(study)
    peers = defaultdict(set)
    for group in signatures.values():
        if len(group) > 1:
            for accepted in group.intersection(split):
                peers[accepted].update(group - {accepted})
    needed = set(split)
    for group in peers.values():
        needed.update(group)
    return {"version": "petwb-metadata-acquisition-1", "report_source": "same_exam_original_report",
            "cohort": "reported_bone_metastasis", "modalities": ["CT", "PET"], "license": LICENSE,
            "source_checksums": {key: files[key]["checksum"] for key in ("rawdata.zip", "meta_data.csv", "report_zh.xlsx")},
            "central_directory_entries_sha256": ARCHIVE_INDEX_SHA256, "paired_source_studies": len(pairs),
            "text_candidate_studies": len(candidates), "text_decisions_sha256": digest(candidates),
            "decisions": dict(Counter(candidates.values())), "text_eligible_studies": len(split),
            "source_patients_text_eligible": len(split), "patient_basis": "publisher one-patient-one-exam design",
            "frozen_split": split, "scheduled_studies": sorted(needed),
            "identity_only_studies": sorted(needed - split.keys()),
            "possible_byte_identity_peers": {key: sorted(value) for key, value in peers.items()},
            "skipped_before_download": sorted(candidates.keys() - needed),
            "all_candidate_range_bytes": sum(spans.values()),
            "scheduled_range_bytes": sum(spans[key] for key in needed),
            "scheduled_extracted_bytes": sum(entry.file_size for key in needed for _, entry in pairs[key]),
            "parent_manifest_sha256": parent["manifest_sha256"] if parent else None}


def freeze_plan(work, plan):
    path = work / "download-plan.json"
    if path.exists():
        require(read_json(path) == plan, "Frozen PETWB acquisition plan changed")
    else:
        write_json(path, plan)


def staging_studies(stage, candidates):
    existing = {p.name for p in (stage / "studies").iterdir()}
    require(existing <= candidates.keys(), "Unexpected study in PETWB staging directory")
    return existing


def record_yield(work, stage, manifest, newly_queued, started, planned):
    elapsed = time.monotonic() - started
    delivered = set()
    for split in ("train", "validation", "test"):
        with (stage / f"{split}.jsonl").open(encoding="utf-8") as stream:
            delivered.update(json.loads(line)["study_id"] for line in stream if line.strip())
    new = len(delivered.intersection(newly_queued))
    append_event(work / "yield.jsonl", {
        "release": manifest["release"], "plan_sha256": manifest["acquisition_plan_sha256"],
        "planning_seconds": planned - started, "acquisition_and_delivery_seconds": elapsed - (planned - started),
        "build_seconds": elapsed, "newly_queued_source_exams": len(newly_queued),
        "delivered_exams": len(delivered), "newly_materialized_eligible_exams": new,
        "reused_eligible_exams": len(delivered) - new,
        "newly_materialized_eligible_exams_per_build_hour": 3600 * new / elapsed if newly_queued and elapsed > 0 else None})


def deliver(stage, candidates, receipts, failures, source, files, reports, *, version=NAME, parent=None, plan=None):
    split = frozen_split(candidates, parent)
    # write_json sorts keys; derive row order from source identities on every replay.
    eligible = sorted(split, key=lambda key: digest([NAME, key]))
    unresolved = set()
    if plan is not None:
        require(plan["frozen_split"] == split and plan["text_decisions_sha256"] == digest(candidates),
                "PETWB release differs from its acquisition plan")
        unresolved = {k for k, peers in plan["possible_byte_identity_peers"].items() if not set(peers) <= receipts.keys()}
    volume_ids = defaultdict(set)
    for key, receipt in receipts.items():
        for filename in ("ct.nii.gz", "pet.nii.gz"):
            volume_ids[filename, receipt["files"][filename]["sha256"]].add(key)
    duplicates = {key for group in volume_ids.values() if len(group) > 1 for key in group}
    counts = Counter()
    for partition in ("train", "validation", "test"):
        rows = []
        for key in eligible:
            if key not in receipts or key in duplicates or key in unresolved or split[key] != partition:
                continue
            findings, impression = reports[key]
            rows.append({"task": "whole_body_fdg_pet_ct_rrg", "study_id": key, "patient_group": key,
                         "images": [f"studies/{key}/ct.nii.gz", f"studies/{key}/pet.nii.gz"],
                         "modalities": ["CT", "PET"], "prompt": PROMPT, "findings": findings,
                         "impression": impression, "report_language": "zh",
                         "reference": "deidentified_original_clinical_report"})
        counts[partition] = len(rows)
        (stage / f"{partition}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    write_json(stage / "audit.json", {"text_decisions": candidates, "frozen_split": split,
                                    "downloads_failed": failures, "byte_duplicate_studies": sorted(duplicates),
                                    "unresolved_identity_studies": sorted(unresolved)})
    manifest = {"release": version, "status": "partial", "target_exams": 1000,
                "primary_bone_tumor_exams": 0, "accepted_bone_metastasis_exams": sum(counts.values()),
                "counts": dict(counts), "paired_source_rows": len(reports), "candidate_studies": len(candidates),
                "quality_decisions": dict(Counter(candidates.values())),
                "downloaded_study_pairs": len(receipts), "failed_downloads": len(failures),
                "byte_duplicate_studies": len(duplicates),
                "source_bytes": sum(item["bytes"] for receipt in receipts.values()
                                    for item in receipt["files"].values()),
                "sources": source,
                "source_files": {filename: {k: files[filename][k] for k in ("checksum", "size", "record")}
                                 for filename in ("rawdata.zip", "report_zh.xlsx", "meta_data.csv")},
                "whole_zip_checksum_verified": False, "framework_preprocessing_verified": False,
                "data_formats": ["NIfTI-1", "BIDS JSON", "JSONL"], "medical_review": False,
                "split_unit": "source patient; one examination per patient reported by publisher",
                "duplicate_check": "Exact SHA256 by modality over all downloaded volume files",
                "split_manifest_sha256": digest(split),
                "index_sha256": {f"{name}.jsonl": sha(stage / f"{name}.jsonl") for name in counts}}
    if parent is not None:
        require(set(parent["split"]) <= set(receipts) - duplicates - unresolved, "Inherited studies failed download or duplicate checks")
        manifest.update(parent_release=parent["release"], parent_manifest_sha256=parent["manifest_sha256"],
                        net_new_accepted_exams=sum(counts.values()) - len(parent["split"]),
                        split_policy="retain_v1_split_and_assign_new_studies_to_train")
    if plan is not None:
        manifest.update(acquisition_policy=plan["version"], acquisition_plan_sha256=digest(plan),
                        unresolved_identity_studies=len(unresolved))
    write_json(stage / "manifest.json", manifest)
    (stage / "DATA_CARD.md").write_text(
        "# PETWB-REP 骨转移中文报告生成子集\n\n"
        "输入为同次全身 FDG PET 与 CT 完整体数据。输出为去标识中文原报告的影像描述和报告诊断。"
        "报告保持原文。病例来自同一中心的多癌种转诊队列。\n\n"
        "分组按发布者的一人一检设计。初筛要求原报告诊断含明确的骨转移表述。"
        "疑似、否定、历史表述和明显依赖既往检查比较的样本从训练清单中隔离。"
        + ("v2 增加明确写出骨骼部位及转移结论的检查。旧划分保持冻结，新增检查均进入训练。"
           if parent else "初版筛选以通用骨转移词汇为依据。")
        + "骨转移表述为原报告结论，独立医学复核待完成。\n\n"
        "JSONL 指向原始三维 NIfTI。模型端体数据输入适配和训练预处理待验收。"
        "此批为骨转移研究子集，原发骨肿瘤的原报告配对和 1,000 检查目标均待完成。"
        "manifest.json 记录来源、许可、划分与数量。每例 receipt.json 记录发布者文件路径、"
        "ZIP CRC32、文件 SHA256 和 NIfTI 几何检查。\n\n"
        f"来源 [PETWB-REP 影像和元数据]({ZENODO}/records/{IMAGES_RECORD})，"
        f"[修复版中文原报告]({ZENODO}/records/{REPORTS_RECORD})。"
        "按发布者数据页采用 CC BY 4.0。署名和 DOI 见 manifest.json。\n",
        encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--publish", type=Path)
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 17))
    parser.add_argument("--source-cache", type=Path, help="Use only existing pinned metadata and ZIP directory from this run")
    parser.add_argument("--plan-only", action="store_true", help="Write the source, split and byte plan before reading any image")
    args = parser.parse_args()
    if args.plan_only and args.publish:
        parser.error("--plan-only and --publish cannot be combined")
    with RunLock(args.run):
        started = time.monotonic()
        if args.publish:
            require(not args.publish.exists(), "Publication path already exists")
        work = args.run
        stage = work / "dataset"
        source, files, reports, pairs, ends, index = source_inputs(work, args.source_cache)
        candidates = original_decisions(reports)
        plan = acquisition_plan(candidates, pairs, ends, files)
        freeze_plan(work, plan)
        print(f"Matched {len(reports)} reports, scheduled {len(plan['scheduled_studies'])} of {len(candidates)} "
              f"candidate studies ({plan['scheduled_range_bytes']} archive bytes before cache).", flush=True)
        if args.plan_only:
            return
        (work / "ranges").mkdir(exist_ok=True)
        (stage / "studies").mkdir(parents=True, exist_ok=True)
        cached = staging_studies(stage, candidates)
        newly_queued = set(plan["scheduled_studies"]) - cached
        planned = time.monotonic()
        receipts = {}
        failures = {}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            priority = sorted(newly_queued | cached,
                              key=lambda key: (candidates[key] != "accepted", digest([NAME, key])))
            scheduled = {pool.submit(fetch_study, key, pairs[key], ends, index, stage): key for key in priority}
            for future in as_completed(scheduled):
                key = scheduled[future]
                try:
                    receipts[key] = future.result()
                    print(f"Verified {len(receipts)}/{len(priority)} studies", flush=True)
                except (OSError, EOFError, ValueError, BadZipFile, httpx.HTTPError) as exc:
                    failures[key] = f"{type(exc).__name__}: {exc}"
                    print(f"Study {key} failed: {failures[key]}", flush=True)
        manifest = deliver(stage, candidates, receipts, failures, source, files, reports, plan=plan)
        record_yield(work, stage, manifest, newly_queued, started, planned)
        if args.publish:
            require(manifest["accepted_bone_metastasis_exams"] > 0, "No eligible verified examination to publish")
            stage.rename(args.publish)
        write_json(work / "result.json", manifest)
        print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
