"""Build a separate noncommercial ViMed-PET source-pair candidate set."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import tempfile
import unicodedata
from urllib.parse import quote
import zlib

import httpx
import numpy as np

from audit_public_vimed_pet import (
    HUB, LICENSE, LOCAL, SECONDARY, UNCERTAINTY, discover, groups, read_report,
)
from build_petwb_bone_rrg import read_json, require, sha, write_json
from finetune_data_lab.storage import RunLock


VERSION = "vimed-pet-bone-metastasis-research-v1"
MIB = 1 << 20
ATTRIBUTION = "Nguyen et al., ViMed-PET, NeurIPS 2025, arXiv:2509.24739"
PROXIMITY = re.compile(r"\bhạch\b|\b(?:trước|sau) xương\b|xâm lấn (?:vào )?xương|đã được điều trị")
PRIOR = re.compile(r"so (?:với|sánh).{0,32}(?:trước|phim cũ)|lần chụp trước|chụp lần trước|phim cũ|tổn thương trước đây")
DIRECT = re.compile(r"(?:do (?:metastas(?:is|es)|di căn)|tương ứng (?:với )?tổn thương metastases)")
PSEUDONYM = re.compile(r"patient[_ -]?(\d+)", re.I)


def clean_pair(document, key):
    match = PSEUDONYM.fullmatch(document.get("Họ tên", "").strip())
    require(match and int(match[1]) == int(key.split("-")[1]), "Report pseudonym did not match the archive key")
    findings = document.get("Mô tả hình ảnh")
    impression = document.get("Nhận định kết quả", "")
    require(isinstance(findings, dict) and findings and isinstance(impression, str) and impression.strip(),
            "Report sections are incomplete")
    text = unicodedata.normalize("NFC", impression).casefold()
    clauses = re.split(r"[;\n]+|(?<!\d)\.(?!\d)|\.(?=\s+[^\d])", text)
    if not any(SECONDARY.search(c) and DIRECT.search(c) and not (UNCERTAINTY.search(c) or PROXIMITY.search(c))
               for c in clauses):
        return None, "skeletal_origin_not_explicit"
    if PRIOR.search(unicodedata.normalize("NFC", json.dumps(findings, ensure_ascii=False)).casefold()) or PRIOR.search(text):
        return None, "prior_comparison"
    return {"findings": findings, "impression": impression}, "accepted"


def source_windows(archive, part, offset, length):
    while length:
        file, size = archive.parts[part]
        require(0 <= offset < size, "Unexpected volume ZIP position")
        count = min(length, size - offset)
        yield part, file, size, offset, count
        length -= count
        if length:
            part += 1
            offset = 0


def start_of_payload(archive, client, member):
    length = LOCAL.size + len(member.name.encode("utf-8")) + 1024
    head = bytearray()
    for disk, _, _, start, count in source_windows(archive, member.part, member.offset, length):
        head.extend(archive.range(client, disk, start, count))
    hdr = LOCAL.unpack_from(head)
    stop = LOCAL.size + hdr[-2]
    require(hdr[0] == b"PK\x03\x04" and hdr[3] == member.method and
            head[LOCAL.size:stop].decode("utf-8") == member.name, "Volume local header mismatch")
    part = member.part
    offset = member.offset + stop + hdr[-1]
    while offset >= archive.parts[part][1]:
        offset -= archive.parts[part][1]
        part += 1
    return part, offset


def volume(archive, client, member, target):
    require(member.method in (0, 8) and 0 < member.compressed <= 160*MIB and
            0 < member.expanded <= 512*MIB, "Volume exceeds pinned extraction bounds")
    disk, offset = start_of_payload(archive, client, member)
    codec = zlib.decompressobj(-15) if member.method == 8 else None
    crc = size = 0
    with target.open("wb") as out:
        for _, filename, total, start, count in source_windows(archive, disk, offset, member.compressed):
            end = start + count - 1
            url = f"{HUB}/datasets/{archive.repo}/resolve/{archive.revision}/{quote(filename, safe='/')}"
            headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
            with client.stream("GET", url, headers=headers) as response:
                response.raise_for_status()
                require(response.status_code == 206 and response.headers.get("content-range") ==
                        f"bytes {start}-{end}/{total}" and response.headers.get("content-encoding", "identity") ==
                        "identity", "Volume range was not honored")
                wire = 0
                for block in response.iter_raw(chunk_size=MIB):
                    wire += len(block)
                    require(wire <= count, "Unexpected oversized ZIP response")
                    data = codec.decompress(block, min(member.expanded - size + 1, 64*MIB)) if codec else block
                    require(codec is None or (not codec.unconsumed_tail and not codec.unused_data),
                            "Invalid ZIP volume tail")
                    size += len(data)
                    require(size <= member.expanded, "Decoded ZIP member too long")
                    crc = zlib.crc32(data, crc)
                    out.write(data)
                require(wire == count, "Truncated volume range")
    require(size == member.expanded and crc == member.crc and (codec is None or codec.eof),
            "Volume ZIP CRC or size mismatch")
    array = np.load(target, mmap_mode="r", allow_pickle=False)
    require(len(array.shape) == 3 and all(n > 1 for n in array.shape) and array.dtype.kind in "iuf" and
            array.offset + array.nbytes == size, "Invalid NPY volume payload or shape")
    return {"source_member": member.name, "zip_crc32": f"{crc:08x}", "bytes": size,
            "shape": list(array.shape), "dtype": str(array.dtype), "sha256": sha(target)}


def download(stage, row, archive, members):
    key = row["year_scoped_id"]
    target = stage / "exams" / key
    if target.exists():
        receipt = read_json(target / "receipt.json")
        require(set(receipt["files"]) == {"ct.npy", "pet.npy"} and
                receipt["source_report_sha256"] == row["report_sha256"] and
                all((target / f).stat().st_size == p["bytes"] and sha(target / f) == p["sha256"]
                    for f, p in receipt["files"].items()), "Saved research pair failed integrity")
        return receipt
    for attempt in range(2):
        try:
            with tempfile.TemporaryDirectory(dir=stage.parent) as scratch, \
                    httpx.Client(follow_redirects=True, timeout=45) as client:
                path = Path(scratch) / key
                path.mkdir()
                files = {f"{kind}.npy": volume(archive, client, members[row[f"{kind}_member"]], path / f"{kind}.npy")
                         for kind in ("ct", "pet")}
                receipt = {"source_report_sha256": row["report_sha256"], "files": files}
                write_json(path / "receipt.json", receipt)
                path.rename(target)
                return receipt
        except (httpx.HTTPError, OSError, ValueError):
            if attempt:
                raise


def screen(audit, archives, reserved):
    configs = {}
    decisions = Counter()
    eligible = []
    with httpx.Client(follow_redirects=True, timeout=30) as client:
        for run in audit["archives"]:
            name = run["archive"]
            archive = archives[name]
            require(run["source"] == archive.repo and run["revision"] == archive.revision, "Audit source changed")
            members = archive.directory(client)
            configs[name] = (archive, members)
            candidates = {r["report_path"]: r for r in run["candidates"]
                          if r["category"] == "bone_metastasis_term" and r["paired_members_listed"]}
            for batch, end in groups(archive, [members[path] for path in candidates]):
                first = batch[0]
                window = archive.range(client, first.part, first.offset, end-first.offset) if end is not None else None
                for member in batch:
                    row = candidates[member.name]
                    key = row["year_scoped_id"]
                    require(tuple(key.split("-")) not in reserved, "Publisher test case in candidate list")
                    document, checksum = read_report(archive, client, member,
                                                    window[member.offset-first.offset:] if window is not None else None)
                    require(checksum == row["report_sha256"], "Original report changed from audit")
                    report, result = clean_pair(document, key)
                    decisions[result] += 1
                    if report:
                        eligible.append({**row, **report})
    require(len({r["year_scoped_id"] for r in eligible}) == len(eligible), "Repeated source examination identity")
    return configs, decisions, eligible


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--audit", type=Path, required=True)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--publish", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=12, choices=range(1, 17))
    args = cli.parse_args()
    with RunLock(args.run):
        require(not args.publish.exists(), "Publication cannot replace a prior version")
        stage = args.run / "dataset"
        (stage / "exams").mkdir(parents=True, exist_ok=True)
        audit = read_json(args.audit)
        with httpx.Client(follow_redirects=True, timeout=30) as client:
            archives, reserved = discover(client)
        configs, decisions, eligible = screen(audit, archives, reserved)
        payload = sum(row["paired_compressed_bytes"] for row in eligible)
        require(0 < payload <= 4_000_000_000, "Candidate transfer exceeds target")
        print(f"Selected {len(eligible)} exact source report pairs, {payload} ZIP bytes, {dict(decisions)}", flush=True)
        write_json(args.run / "selection.json", {
            "studies": [{k: v for k, v in r.items() if k not in ("findings", "impression")} for r in eligible],
            "counts": dict(decisions),
        })
        receipts, failures = {}, {}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(download, stage, row, *configs[row["archive"]]): row for row in eligible}
            for future in as_completed(jobs):
                key = jobs[future]["year_scoped_id"]
                try:
                    receipts[key] = future.result()
                    print(f"Verified {len(receipts)}/{len(eligible)} ViMed-PET pairs", flush=True)
                except (httpx.HTTPError, OSError, ValueError) as exc:
                    failures[key] = f"{type(exc).__name__}: {exc}"
                    print(f"Volume pair unavailable: {key} ({type(exc).__name__})", flush=True)
        keys_by_hash = defaultdict(set)
        for key, receipt in receipts.items():
            for entry in receipt["files"].values():
                keys_by_hash[entry["sha256"]].add(key)
        duplicated = {key for keys in keys_by_hash.values() if len(keys) > 1 for key in keys}
        rows = []
        for row in eligible:
            key = row["year_scoped_id"]
            if key not in receipts or key in duplicated:
                continue
            rows.append({"task": "whole_body_fdg_pet_ct_rrg", "report_language": "vi",
                         "study_id": key, "images": [f"exams/{key}/ct.npy", f"exams/{key}/pet.npy"],
                         "modalities": ["CT", "PET"], "findings": row["findings"], "impression": row["impression"],
                         "source_archive": row["archive"], "source_report_path": row["report_path"],
                         "reference": "original_clinical_report_sections", "review_status": "candidate_only"})
        require(bool(rows), "No verified candidate to publish")
        (stage / "candidates.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        write_json(stage / "manifest.json", {
            "version": VERSION, "license": LICENSE, "attribution": ATTRIBUTION,
            "data_scope": "noncommercial-research", "source_access": "public-anonymous",
            "source_count_scanned": audit["counts"]["reports_read"], "source_audit_sha256": sha(args.audit),
            "downloaded": len(receipts), "paired_candidates": len(rows), "training_eligible": False,
            "independent_patient_identity": "unverified", "publisher_medical_test_groups_excluded": len(reserved),
            "source_bytes": sum(info["bytes"] for r in receipts.values() for info in r["files"].values()),
            "selected_compressed_archive_bytes": payload, "selection": dict(decisions), "failed": failures,
            "duplicate_study_ids": sorted(duplicated), "candidate_jsonl_sha256": sha(stage / "candidates.jsonl"),
            "sources": {name: {"repo": a.repo, "revision": a.revision} for name, (a, _) in configs.items()},
        })
        (stage / "DATA_CARD.md").write_text(
            "# ViMed-PET 越南语骨转移报告候选\n\n"
            "每条检查配对全身 FDG PET、CT 的源 NPY 与原报告所见、印象段。"
            "原报告的姓名、出生年、检查日期、指征和病史字段从该版本剔除。"
            "选入依据是原报告中明确关联骨部位与转移的句子。\n\n"
            "官方医学测试组已按来源年份和编号排除。全局患者映射和模型三维预处理待核实，"
            "本包的所有记录均标为候选，作为独立越南语非商业研究数据保留。\n\n"
            f"来源 {ATTRIBUTION}，许可 CC BY-NC-SA 4.0。"
            "详细版本及审核结果见 manifest.json。\n", encoding="utf-8")
        result = read_json(stage / "manifest.json")
        stage.rename(args.publish)
        write_json(args.run / "result.json", result)
        print(f"Published {len(rows)} candidate exams, {len(failures)} failed downloads", flush=True)


if __name__ == "__main__":
    main()
