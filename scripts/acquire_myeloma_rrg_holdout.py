"""Freeze patient groups and download official IDC CT and lesion SEG for RRG."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
from urllib.parse import quote, urlsplit
from xml.etree import ElementTree as ET

import httpx

from finetune_data_lab.storage import RunLock, digest, read_json, write_json

CONTRACT = "myeloma-rrg-holdout-1"
EXPANDED_CONTRACT = "myeloma-rrg-holdout-2"
COLLECTION = "spinal_multiple_myeloma_seg"
SOURCE_URL = "https://www.cancerimagingarchive.net/collection/spinal-multiple-myeloma-seg/"
DOI = "10.7937/k4qv-hh78"
IDC_RELEASE = "25.0.5-0-gf08b112"
IDC_BASE = "https://idc-open-data.s3.amazonaws.com"
IDC_GOOGLE_MIRROR = "https://storage.googleapis.com/idc-open-data"
LESION_CODE = ["Neoplasm"]
PER_SPLIT = 12
OBJECT_PART_BYTES = 8 << 20
PARTITIONS = ("validation", "test")
UID_PATTERN = r"[0-9]+(?:\.[0-9]+)*"
BUCKET_PREFIX_PATTERN = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}/"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_digest(path, algorithm="sha256"):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def series_pin(source, *, max_instances=1500):
    require(source["license_short_name"] == "CC BY 4.0", "Unexpected collection license")
    path = urlsplit(source["series_aws_url"])
    prefix = path.path.removeprefix("/").removesuffix("*")
    require(path.scheme == "s3" and path.netloc == "idc-open-data" and re.fullmatch(BUCKET_PREFIX_PATTERN, prefix),
            "Unexpected official IDC object prefix")
    uid = source["SeriesInstanceUID"]
    require(re.fullmatch(UID_PATTERN, uid) and 1 <= source["instanceCount"] <= max_instances, "Invalid indexed series")
    return {"series_uid": uid, "prefix": prefix, "instance_count": source["instanceCount"],
            "series_description": source["SeriesDescription"], "index_byte_estimate": round(source["series_size_MB"] * 1e6)}


def freeze(run, index, links, parent=None):
    import pyarrow.parquet as pq

    entries = pq.read_table(index).to_pylist()
    citations = {r["seg_uid"]: r for r in pq.read_table(links).to_pylist()}
    exams = defaultdict(list)
    for entry in entries:
        require(entry["collection_id"] == COLLECTION, "Unexpected collection")
        exams[entry["StudyInstanceUID"]].append(entry)
    patients = defaultdict(list)
    for uid, rows in sorted(exams.items()):
        patient, = {r["PatientID"] for r in rows}
        mask, = [r for r in rows if r["Modality"] == "SEG" and
                 citations[r["SeriesInstanceUID"]]["SegmentedPropertyType_CodeMeanings"] == LESION_CODE]
        reference = citations[mask["SeriesInstanceUID"]]["segmented_SeriesInstanceUID"]
        direct = [row for row in rows if row["Modality"] == "CT" and row["SeriesInstanceUID"] == reference]
        vmi, = [row for row in rows if row["Modality"] == "CT" and row["SeriesDescription"] == "MonoE 40keV[HU]"]
        ct = direct[0] if direct else vmi
        conv, = [row for row in rows if row["Modality"] == "CT" and row["SeriesDescription"].endswith("_konv")]
        exam = conv["SeriesDescription"].removesuffix("_konv")
        require(re.fullmatch(r"Myel_\d{3}(?:_[ab])?", exam) and exam[:8] == patient and re.fullmatch(UID_PATTERN, uid),
                "Source exam could not be bound to a patient")
        patients[patient].append({"patient": patient, "exam": exam, "study_uid": uid,
                                  "ct": series_pin(ct), "seg": series_pin(mask), "index_seg_reference_uid": reference})
    require(len(patients) == 67 and len(exams) == 72 and len(citations) == 144, "Source inventory drift")
    ordered = sorted(patients, key=lambda patient: digest([CONTRACT, patient]))
    assignments = {patient: PARTITIONS[i % 2] for i, patient in enumerate(ordered)}
    cohort, full_cohort = [], []
    for split in PARTITIONS:
        pool = [min(patients[patient], key=lambda row: (row["ct"]["index_byte_estimate"], row["exam"]))
                for patient in ordered if assignments[patient] == split]
        # Start with a bounded cohort and preserve all patient assignments for later expansion.
        pool.sort(key=lambda row: (row["ct"]["index_byte_estimate"] + row["seg"]["index_byte_estimate"], row["exam"]))
        ordered_rows = [row | {"split": split} for row in pool]
        cohort.extend(ordered_rows[:PER_SPLIT])
        full_cohort.extend(ordered_rows)
    require(len({row["exam"] for row in cohort}) == 24 and len({row["patient"] for row in cohort}) == 24,
            "Unexpected cohort cardinality")
    plan = {
        "contract": CONTRACT, "source_url": SOURCE_URL, "doi": DOI, "license": "CC-BY-4.0",
        "idc_version": IDC_RELEASE, "source_index_sha256": file_digest(index),
        "source_seg_links_sha256": file_digest(links), "patient_splits": assignments, "cohort": cohort,
        "all_source_exams": len(exams), "all_source_patients": len(patients),
    }
    if parent is not None:
        parent_selection, parent_manifest = parent / "selection.json", parent / "manifest.json"
        receipt = read_json(parent.with_suffix(".validation.json"))
        have = read_json(parent_selection)
        require(have == plan and receipt["status"] == "passed" and
                receipt["manifest_sha256"] == file_digest(parent_manifest) and
                receipt["frozen_selection_sha256"] == file_digest(parent_selection),
                "Parent assessment, source inventory or frozen patients differ")
        inherited = {row["patient"] for row in cohort}
        additions = [row for row in full_cohort if row["patient"] not in inherited]
        require(len(additions) == 43 and set(assignments) == {row["patient"] for row in full_cohort},
                "Expanded cohort differs from frozen patient census")
        plan = plan | {
            "contract": EXPANDED_CONTRACT, "cohort": cohort + additions,
            "parent": {"contract": CONTRACT, "manifest_sha256": receipt["manifest_sha256"],
                       "selection_sha256": receipt["frozen_selection_sha256"],
                       "inherited_exams": [row["exam"] for row in cohort]},
        }
    path = run / "selection.json"
    if path.exists():
        require(read_json(path) == plan, "Frozen cohort drift")
    else:
        write_json(path, plan)
    return plan


async def inventory(client, series, *, host=IDC_BASE):
    prefix = series["prefix"]
    rows = []
    params = {"list-type": "2", "prefix": prefix}
    for _ in range(3):
        for attempt in range(4):
            try:
                response = await client.get(host, params=params)
                response.raise_for_status()
                break
            except httpx.HTTPError:
                if attempt == 3:
                    raise
                await asyncio.sleep(1 + attempt)
        root = ET.fromstring(response.content)
        for child in root.findall("{*}Contents"):
            key = child.findtext("{*}Key")
            relative = key.removeprefix(prefix)
            size = int(child.findtext("{*}Size"))
            etag = child.findtext("{*}ETag").strip('"')
            require(key == prefix + relative and re.fullmatch(r"[a-zA-Z0-9.-]+\.dcm", relative) and 0 < size < 160_000_000
                    and re.fullmatch(r"[a-f0-9]{32}(?:-[1-9][0-9]*)?", etag), "Unexpected IDC object")
            rows.append({"name": relative, "bytes": size, "etag": etag})
        token = root.findtext("{*}NextContinuationToken")
        if not token:
            break
        params["continuation-token"] = token
    require(len({r["name"] for r in rows}) == len(rows) == series["instance_count"], "IDC object count differs from source index")
    require(abs(sum(r["bytes"] for r in rows) - series["index_byte_estimate"]) < 2048, "IDC object byte count differs from source index")
    return sorted(rows, key=lambda r: r["name"])


async def transfer(client, gate, url, row, path, start, length, *, mirror=None):
    async with gate:
        for attempt in range(4):
            have = path.stat().st_size if path.exists() else 0
            require(have <= length, "Saved object range exceeds expected length")
            if have == length:
                return
            headers = {"If-Match": '"' + row["etag"] + '"'}
            begin, end = start+have, start+length-1
            if begin != 0 or length != row["bytes"]:
                headers["Range"] = f"bytes={begin}-{end}"
            try:
                endpoint = mirror if mirror is not None and attempt % 2 == 0 else url
                async with client.stream("GET", endpoint, headers=headers) as response:
                    response.raise_for_status()
                    require(response.headers.get("etag", "").strip('"') == row["etag"], "Object ETag changed")
                    if "Range" in headers:
                        require(response.status_code == 206 and response.headers.get("content-range") ==
                                f"bytes {begin}-{end}/{row['bytes']}", "Object range response changed")
                    else:
                        require(response.status_code == 200, "Expected complete IDC object response")
                    require(response.headers.get("content-encoding", "identity") == "identity", "Object encoding changed")
                    with path.open("ab") as target:
                        async for data in response.aiter_raw():
                            if have + len(data) > length:
                                target.truncate(have)
                                raise ValueError("IDC object larger than requested range")
                            have += len(data)
                            target.write(data)
                require(have == length, "IDC object stream ended early")
                return
            except (httpx.HTTPError, ValueError) as error:
                if attempt == 3:
                    raise ValueError(f"Four IDC attempts failed: {type(error).__name__}") from error
                await asyncio.sleep(1 + attempt)


async def fetch_object(client, gate, folder, prefix, row, *, prefer_mirror=False):
    path = folder / row["name"]
    if path.is_file() and path.stat().st_size == row["bytes"] and "-" not in row["etag"] and file_digest(path, "md5") == row["etag"]:
        return row | {"sha256": file_digest(path)}
    part = path.with_suffix(".part")
    key = quote(prefix + row["name"])
    url = IDC_BASE + "/" + key
    mirror = IDC_GOOGLE_MIRROR + "/" + key if prefer_mirror and "-" not in row["etag"] else None
    total = row["bytes"]
    have = part.stat().st_size if part.exists() else 0
    require(have <= total, "Saved object exceeds expected length")
    step = OBJECT_PART_BYTES
    plan = [(start, min(step,total-start), folder/f"{path.stem}-{start}.range.part")
            for start in range(have,total,step)]
    if total <= step or not plan:
        await transfer(client, gate, url, row, part, 0, total, mirror=mirror)
    else:
        require(set(folder.glob(f"{path.stem}-*.range.part")).issubset(
            p for _, _, p in plan), "Saved object ranges differ from frozen partition")
        jobs = [transfer(client, gate, url, row, p, start, length, mirror=mirror) for start,length,p in plan]
        outcomes = await asyncio.gather(*jobs, return_exceptions=True)
        failure = next((error for error in outcomes if isinstance(error, BaseException)), None)
        if failure:
            raise failure
        joined = path.with_suffix(".join.part")
        with joined.open("wb") as output:
            for item in ([part] if have else []) + [p for _, _, p in plan]:
                with item.open("rb") as source:
                    shutil.copyfileobj(source,output,length=1<<20)
        require(joined.stat().st_size == total, "Rejoined object exceeds expected size")
        joined.replace(part)
    if "-" not in row["etag"] and file_digest(part,"md5") != row["etag"]:
        # Clear only corrupted pieces, leaving completed source objects intact.
        part.unlink()
        for p in folder.glob(f"{path.stem}-*.range.part"):
            p.unlink()
        raise ValueError("IDC downloaded object failed content hash")
    sha = file_digest(part)
    part.replace(path)
    if total > step:
        for p in folder.glob(f"{path.stem}-*.range.part"):
            p.unlink()
    return row | {"sha256": sha}


async def acquire(run, selection, *, workers, limit, case_workers=4, prefer_mirror=None, objects_per_series=24):
    require(1 <= objects_per_series <= 192, "Invalid per-series object concurrency")
    gate = asyncio.Semaphore(workers)
    limits = httpx.Limits(max_connections=workers, max_keepalive_connections=workers)
    raw = run / "raw"
    raw.mkdir(mode=0o700, exist_ok=True)
    inherited = set(selection.get("parent", {}).get("inherited_exams", ()))
    new_cases = [row for row in selection["cohort"] if row["exam"] not in inherited]
    cohort = sorted(new_cases, key=lambda row: row["ct"]["index_byte_estimate"] + row["seg"]["index_byte_estimate"])
    if limit:
        cohort = cohort[:limit]
    failures = {}
    if prefer_mirror is None:
        prefer_mirror = bool(inherited)
    async with httpx.AsyncClient(limits=limits, timeout=httpx.Timeout(40, connect=12, pool=60),
                                 headers={"Accept-Encoding": "identity"}) as client:
        async def case_series(case, folder, kind):
            series = case[kind]
            destination = folder / kind
            destination.mkdir(exist_ok=True)
            pinned = folder / f"{kind}-inventory.json"
            if pinned.is_file():
                listing = read_json(pinned)
            else:
                if prefer_mirror:
                    try:
                        listing = await inventory(client, series, host=IDC_GOOGLE_MIRROR)
                    except (httpx.HTTPError, ValueError, ET.ParseError):
                        listing = await inventory(client, series)
                else:
                    listing = await inventory(client, series)
                write_json(pinned, listing)
            require(len(listing) == series["instance_count"], "Cached inventory cardinality differs")
            verified = folder / f"{kind}-verified.json"
            if verified.is_file():
                records = read_json(verified)
                require([dict((k, r[k]) for k in ("name", "bytes", "etag")) for r in records] == listing
                        and all(file_digest(destination/r["name"]) == r["sha256"] for r in records),
                        "Previously verified series differs from frozen source")
                return records
            objects = iter(enumerate(listing))
            records = [None] * len(listing)
            errors = []

            async def fetch_next_objects():
                for offset, row in objects:
                    try:
                        records[offset] = await fetch_object(
                            client, gate, destination, series["prefix"], row, prefer_mirror=prefer_mirror)
                    except (ValueError, httpx.HTTPError, OSError) as exc:
                        errors.append(f"{type(exc).__name__}: {exc}")

            await asyncio.gather(*(fetch_next_objects() for _ in range(min(objects_per_series, len(listing)))))
            require(not errors, f"{kind}: {len(errors)} object downloads failed, first: {errors[0] if errors else ''}")
            write_json(verified, records)
            return records

        async def run_case(case):
            folder = raw / case["exam"]
            folder.mkdir(exist_ok=True)
            frozen_receipt = folder / "receipt.json"
            if frozen_receipt.is_file():
                require(read_json(frozen_receipt)["case"] == case, "Stored acquisition differs from frozen cohort")
                return
            kinds = ("seg", "ct")
            outcomes = await asyncio.gather(*(case_series(case, folder, kind) for kind in kinds), return_exceptions=True)
            issue = [f"{kind}: {type(result).__name__}: {result}"
                     for kind, result in zip(kinds, outcomes, strict=True) if isinstance(result, BaseException)]
            if issue:
                failures[case["exam"]] = " | ".join(issue)
                print(f"PARTIAL {case['exam']}: {failures[case['exam']]}", flush=True)
            else:
                records = dict(zip(kinds, outcomes, strict=True))
                write_json(frozen_receipt, {"case": case, "objects": records})
                print(f"ACQUIRED {case['split']} {case['exam']} ({len(records['ct'])} CT objects)", flush=True)

        pending = asyncio.Queue()
        for case in cohort:
            pending.put_nowait(case)

        async def worker():
            while not pending.empty():
                await run_case(pending.get_nowait())

        await asyncio.gather(*(worker() for _ in range(case_workers)))
    done = [case for case in new_cases if (raw / case["exam"] / "receipt.json").is_file()]
    progress = {"downloaded": len(done), "by_split": dict(Counter(r["split"] for r in done)), "failures": failures}
    if inherited:
        progress.update({"inherited": len(inherited), "new_target": len(new_cases)})
    write_json(run / "acquisition.json", progress)
    return progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--seg-links", type=Path)
    parser.add_argument("--extend-from", type=Path,
                        help="Build an expanded plan from a verified immutable v1 release")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--workers", type=int, default=48, choices=range(1, 193))
    parser.add_argument("--case-workers", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if bool(args.index) != bool(args.seg_links):
        parser.error("--index and --seg-links must be supplied together")
    if args.extend_from and not args.index:
        parser.error("--extend-from requires both frozen source indexes")
    with RunLock(args.run):
        if args.index and args.seg_links:
            plan = freeze(args.run, args.index, args.seg_links, args.extend_from)
            inherited = set(plan.get("parent", {}).get("inherited_exams", ()))
            print(json.dumps({"selected": len(plan["cohort"]), "inherited": len(inherited),
                "new_estimated_bytes": sum(x[k]["index_byte_estimate"] for x in plan["cohort"]
                    if x["exam"] not in inherited for k in ("ct", "seg"))}), flush=True)
        else:
            plan = read_json(args.run / "selection.json")
        if args.download:
            print(json.dumps(asyncio.run(acquire(args.run, plan, workers=args.workers, limit=args.limit, case_workers=args.case_workers))), flush=True)


if __name__ == "__main__":
    main()
