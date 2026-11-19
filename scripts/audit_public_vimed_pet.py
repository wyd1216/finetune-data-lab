"""Read ViMed-PET report members of the public split ZIPs without downloading volumes."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import struct
import unicodedata
from urllib.parse import quote
import zlib

import httpx

from finetune_data_lab.storage import RunLock, write_json

from build_petwb_bone_rrg import require


HUB = "https://huggingface.co"
REVISIONS = {
    "dacthai2807/ViMed-PET-part1": "b7d40f0dc08a3af6f4e51a182fcb909a725f530c",
    "Duc2305/ViMed-PET-part2": "03ae5a7682be725e5cbf2e47b4f13dc240bb3147",
    "dacthai2k/ViMed-PET-part3": "9fd6c92205c801850e4995aad79cabbb7caadf67",
}
LICENSE = "cc-by-nc-sa-4.0"
EOCD = struct.Struct("<4s4H2IH")
CENTRAL = struct.Struct("<4s6H3I5H2I")
LOCAL = struct.Struct("<4s5H3I2H")
REPORT = re.compile(r"/reports/(day_\d+_patient_(\d+))\.json$")
PRIMARY = re.compile(r"(?:osteo\s*sarcoma|chondro\s*sarcoma|ewing|sarcom[a]? xương|ung thư xương nguyên phát|u xương nguyên phát)")
BONE_SITE = r"(?:xương|đốt sống|thân đốt|cột sống)"
METASTASIS = r"(?:di căn|metastases|metastasis|metastatic|tổn thương thứ phát)"
SECONDARY = re.compile(rf"(?:{BONE_SITE}.{{0,85}}\b{METASTASIS}\b|\b{METASTASIS}\b.{{0,60}}{BONE_SITE})")
UNCERTAINTY = re.compile(r"không|chưa|theo dõi|nghi(?: ngờ)?|có thể|loại trừ|tiền sử|sau điều trị|khả năng|nghĩ đến|gợi ý")
MAX_WINDOW = 2 * 1024 * 1024


@dataclass(frozen=True)
class Member:
    name: str
    part: int
    offset: int
    compressed: int
    expanded: int
    crc: int
    method: int


@dataclass(frozen=True)
class Archive:
    repo: str
    revision: str
    parts: tuple

    def range(self, client, part, start, length):
        file, size = self.parts[part]
        end = start + length - 1
        require(0 <= start <= end < size and length <= MAX_WINDOW, "Invalid or oversized audit range")
        url = f"{HUB}/datasets/{self.repo}/resolve/{self.revision}/{quote(file, safe='/')}"
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        with client.stream("GET", url, headers=headers) as response:
            response.raise_for_status()
            require(response.status_code == 206 and
                    response.headers.get("content-range") == f"bytes {start}-{end}/{size}" and
                    response.headers.get("content-encoding", "identity") == "identity",
                    "Hub did not honor pinned ZIP range")
            data = bytearray()
            for block in response.iter_raw():
                data.extend(block)
                require(len(data) <= length, "Oversized archive response")
            require(len(data) == length, "Truncated archive response")
        return data

    def directory(self, client):
        final = len(self.parts) - 1
        end_record = self.range(client, final, self.parts[final][1] - EOCD.size, EOCD.size)
        signature, disk, directory_disk, local_count, count, size, offset, comment = EOCD.unpack(end_record)
        require(signature == b"PK\x05\x06" and disk == directory_disk == final and
                local_count == count and comment == 0, "Unsupported split central directory")
        data = self.range(client, final, offset, size)
        members = {}
        position = 0
        while position < len(data):
            row = CENTRAL.unpack_from(data, position)
            require(row[0] == b"PK\x01\x02" and not row[3] & 1 and row[13] <= final,
                    "Invalid or encrypted archive member")
            name_start = position + CENTRAL.size
            name = data[name_start:name_start + row[10]].decode("utf-8")
            require(name not in members, "Duplicate member path")
            members[name] = Member(name, row[13], row[16], row[8], row[9], row[7], row[4])
            position = name_start + sum(row[10:13])
        require(len(members) == count and position == size, "ZIP central member count mismatch")
        return members


def read_report(archive, client, member, window=None):
    # Reports are small and usually adjacent. For a rare part boundary, read just
    # the missing tail from its following part.
    limit = LOCAL.size + len(member.name.encode("utf-8")) + 1024 + member.compressed
    require(0 < member.expanded < 65536 and member.method in (0, 8), "Unexpected report ZIP encoding")
    if window is None:
        available = archive.parts[member.part][1] - member.offset
        payload = archive.range(client, member.part, member.offset, min(available, limit))
        if available < limit and member.part + 1 < len(archive.parts):
            payload += archive.range(client, member.part + 1, 0, limit - available)
    else:
        payload = window
    row = LOCAL.unpack_from(payload)
    require(row[0] == b"PK\x03\x04" and row[3] == member.method, "Report local ZIP header changed")
    filename_end = LOCAL.size + row[-2]
    require(payload[LOCAL.size:filename_end].decode("utf-8") == member.name, "Report local path changed")
    start = filename_end + row[-1]
    compressed = payload[start:start + member.compressed]
    require(len(compressed) == member.compressed, "Report ZIP member truncated")
    if member.method == 8:
        codec = zlib.decompressobj(-15)
        raw = codec.decompress(compressed, member.expanded + 1)
        require(codec.eof and not codec.unused_data, "Invalid compressed report stream")
    else:
        raw = compressed
    require(len(raw) == member.expanded and zlib.crc32(raw) == member.crc, "Report CRC or size mismatch")
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def groups(archive, reports):
    batch = []
    high = 0
    for item in sorted(reports, key=lambda member: (member.part, member.offset)):
        end = item.offset + LOCAL.size + len(item.name.encode("utf-8")) + 1024 + item.compressed
        if end > archive.parts[item.part][1]:
            if batch:
                yield batch, high
                batch = []
            yield [item], None
            continue
        if batch and (item.part != batch[0].part or item.offset - high > 4096 or
                      end - batch[0].offset > MAX_WINDOW):
            yield batch, high
            batch = []
        high = max(high, end) if batch else end
        batch.append(item)
    if batch:
        yield batch, high


def audit_archive(archive, name, reserved):
    with httpx.Client(follow_redirects=True, timeout=30) as client:
        all_members = archive.directory(client)
        reports = [member for path, member in all_members.items() if REPORT.search(path)]
        counts = Counter()
        candidates = []
        requests = 2
        year = name.removeprefix("PETCT_")[:4]
        for batch, end in groups(archive, reports):
            first = batch[0]
            window = archive.range(client, first.part, first.offset, end - first.offset) if end is not None else None
            requests += 1 if end is not None else 2
            for member in batch:
                key = REPORT.search(member.name)
                identifier = key[2]
                prefix = member.name.split("/reports/")[0]
                ct = f"{prefix}/CT/{key[1]}.npy"
                pet = f"{prefix}/PET/{key[1]}.npy"
                document, checksum = read_report(
                    archive, client, member, window[member.offset - first.offset:] if window is not None else None)
                counts["reports_read"] += 1
                pseudonym = document.get("Họ tên", "")
                if not isinstance(pseudonym, str) or not re.fullmatch(r"patient[_ -]?\d+", pseudonym.strip(), re.I):
                    counts["name_field_not_recognized_as_pseudonym"] += 1
                    continue
                if (year, identifier) in reserved:
                    counts["reserved_test"] += 1
                    continue
                impression = document.get("Nhận định kết quả", "")
                findings = document.get("Mô tả hình ảnh")
                if not isinstance(impression, str) or not impression.strip() or not findings:
                    counts["incomplete_report"] += 1
                    continue
                impression = unicodedata.normalize("NFC", impression).casefold()
                clauses = re.split(r"[;\n]+|(?<!\d)\.(?!\d)|\.(?=\s+[^\d])", impression)
                primary = [clause for clause in clauses if PRIMARY.search(clause)]
                secondary = [clause for clause in clauses if SECONDARY.search(clause)]
                if not (primary or secondary):
                    continue
                category = (
                    "primary_bone_term" if any(not UNCERTAINTY.search(c) for c in primary)
                    else "bone_metastasis_term" if any(not UNCERTAINTY.search(c) for c in secondary)
                    else "uncertain_mention"
                )
                paired = ct in all_members and pet in all_members
                counts[category] += 1
                candidates.append({
                    "archive": name, "year_scoped_id": f"{year}-{identifier}", "report_path": member.name,
                    "report_sha256": checksum, "category": category, "paired_members_listed": paired,
                    "ct_member": ct if paired else None, "pet_member": pet if paired else None,
                    "paired_compressed_bytes": sum(all_members[x].compressed for x in (ct, pet)) if paired else None,
                })
        print(f"{name}: {dict(counts)} (approximately {requests} ZIP range requests)", flush=True)
        return {"source": archive.repo, "revision": archive.revision, "archive": name,
                "counts": dict(counts), "candidates": candidates, "estimated_range_requests": requests}


def discover(client):
    archives = {}
    reserved = set()
    for repo, rev in REVISIONS.items():
        info = client.get(f"{HUB}/api/datasets/{repo}/revision/{rev}").raise_for_status().json()
        require(info["sha"] == rev and info["gated"] is False and
                info["cardData"]["license"] == LICENSE, "Public source revision or license mismatch")
        rows = client.get(f"{HUB}/api/datasets/{repo}/tree/{rev}?recursive=true").raise_for_status().json()
        files = {item["path"]: item["size"] for item in rows if item["type"] == "file"}
        for path in files:
            marker = re.fullmatch(r"\.medical_test_set/PETCT_(\d{4})_.+?_patient_(\d+)_REPORT_patient_\2\.json", path)
            if marker:
                reserved.add(marker.groups())
            if not path.endswith(".zip"):
                continue
            stem = path.removesuffix(".zip")
            chunks = sorted(f for f in files if re.fullmatch(re.escape(stem) + r"\.z\d{2}", f))
            require([f"{stem}.z{i:02d}" for i in range(1, len(chunks) + 1)] == chunks, "Missing ZIP part")
            parts = tuple((f, files[f]) for f in [*chunks, path])
            archives[stem] = Archive(repo, rev, parts)
    require(len(reserved) == 80 and len(archives) == 6, "Incomplete source or medical test member index")
    return archives, reserved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    with RunLock(args.run), httpx.Client(follow_redirects=True, timeout=25) as client:
        archives, reserved = discover(client)
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(audit_archive, archive, name, reserved) for name, archive in archives.items()]
            results = [job.result() for job in futures]
        counts = Counter()
        for result in results:
            counts.update(result["counts"])
        write_json(args.run / "source-audit.json", {
            "license": LICENSE, "official_test_groups_excluded": len(reserved),
            "decision_use": "candidate discovery only", "counts": dict(counts), "archives": results,
        })
        print(json.dumps(counts, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
