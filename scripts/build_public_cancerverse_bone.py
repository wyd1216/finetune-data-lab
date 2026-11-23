"""Download same-accession CancerVerse CT and reports for local noncommercial research."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
import csv
import hashlib
import json
from pathlib import Path
import re
import time

import httpx
from huggingface_hub import HfApi, hf_hub_download

from build_petwb_bone_rrg import CHUNK, digest, read_json, require, sha, volume_header, write_json
from finetune_data_lab.rrg_run import TransferLimit
from finetune_data_lab.storage import RunLock


REPO = "BodyMaps/CancerVerse"
REV = "c15802c28cb31b71dee2e680319d522b3bc4cbbf"
META = "CancerVerse_dataset_metadata.csv"
META_SHA = "3e58b8a1b8cb3b9664d446ef4d7ca393c51495af5073119c25596b2d4bb903d8"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/"
VERSION = "cancerverse-bone-nc-v1"
PRIMARY_ADDON_VERSION = "cancerverse-primary-bone-addon-nc-v1"
PRIMARY_ADDON_PARENTS = (VERSION, "cancerverse-vertebral-hemangioma-nc-v1")
PRIMARY_ADDON_RULES = "explicit_current_benign_bone_site_v1"

# These clauses explicitly place the tumor in bone on the indexed examination.
# The metadata is pinned. Clinical history, differential diagnoses, and remote
# follow-up scans pruned from the parent pool are not promoted by this table.
PRIMARY_CURRENT = {
    "STTG3GX55O4V5ACD": ("chondrosarcoma", "expanding the bone structure is observed in the left scapula"),
    "OUJ53Z2ALR2BVBJ6": ("chondrosarcoma", "expanding the bone structure is observed in the left scapula"),
    "YRHE1P64H8XGMB9C": ("enchondroma", "Enchondrom in the left humeral head"),
    "FGDEW17BO9K4IPE7": ("enchondroma", "Enchondroma of the left humeral head"),
    "GON0HCE28O5X8NYN": ("osteochondroma", "Osteochondroma of the right femoral neck"),
    "UDNV6ZEX82FDGMFJ": ("enchondroma", "Preexisting enchondroma of the right humeral head"),
}
PRIMARY_TERM = re.compile(
    r"\b(?:osteosarcom\w*|chondrosarcom\w*|ewing(?:\W{0,4}s)? (?:sarcoma|tumou?r)|"
    r"enchondrom\w*|osteochondrom\w*|chordom\w*|osteoid osteom\w*|non[- ]ossifying fibrom\w*|"
    r"osteoblastom\w*|chondroblastom\w*|giant cell tumou?r of (?:the )?bone)\b", re.I
)
METASTASIS = re.compile(
    r"\b(?:osseous|skeletal|bone|bony)\W+(?:\w+\W+){0,2}metasta\w+|"
    r"\bmetasta\w+\W+(?:\w+\W+){0,4}(?:osseous|skeletal|bone|bony|vertebr\w+)|"
    r"Knochenmetastas|ossär(?:en|e|er)?\W+metasta|kemik metastaz", re.I
)
DIRECT = re.compile(
    r"\b(?:osseous|skeletal|bone|bony)\s+metasta(?:sis|ses|tic (?:lesions?|deposits?))\b|"
    r"\bmetasta(?:sis|ses|tic (?:lesions?|deposits?))\s+(?:of|in|involving|within|throughout|to)\s+"
    r"(?:the\s+)?(?:axial\s+|appendicular\s+|entire\s+|bony\s+)?(?:skeleton|bones?|osseous structures)", re.I
)
EVIDENCE_SITE = re.compile(
    r"\b(?:spine|vertebr\w*|ilium|iliac|pelvi\w*|rib[s]?|fem\w+|humer\w+|acetabul\w+|sacr\w+|"
    r"scapul\w+|stern\w+|clavicl\w*|osteolytic|osteoblastic|osteoplastic|lytic|sclerotic|axial skeleton|"
    r"appendicular skeleton|bone damage|bone destruction)\b", re.I
)
UNCERTAIN = re.compile(
    r"\b(?:no|not|without|suspect\w*|suspici\w+|possib\w+|probab\w+|suggest\w+|likely|unclear|questionable|"
    r"uncertain|indeterminate|equivocal|concerning|could|may|cannot|exclu\w+|differential|ruled out|"
    r"history|indication|known)\b", re.I
)
INDICATION = re.compile(
    r"^\s*[-·•]?\s*(?:for|history|clinically|clinical information|indication|follow[- ]?up|status post|"
    r"in known|with known|known clinical history)\b", re.I
)
COMPARISON = re.compile(
    r"compar(?:ed|ison)|previous (?:examin|scan|stud|CT)|prior (?:examin|scan|stud|CT)|RECIST|baseline|"
    r"interval (?:change|progress|increas|decreas)|progress\w+|regress\w+|unchang\w+|stationar\w+|"
    r"stable\b|pre[- ]existing|increase in size|decrease in size|\b(?:stable|complete|partial) response\b", re.I
)
CLAUSE = re.compile(r"[\n;]+|\.(?=\s+[^0-9])")
VERTEBRAL = re.compile(
    r"\b(?:vertebral(?: body)?|spinal)\s+h[ae]+mangiomas?\b|"
    r"\bh[ae]+mangiomas?\s+(?:in|of|at)\s+(?:the\s+)?(?:pedicle of\s+)?"
    r"(?:[TLSCD](?:WK)?\s*\d{1,2}\b|(?:(?:first|second|third|fourth|fifth|sixth|thoracic|lumbar|cervical|sacral)\s+){0,2}"
    r"vertebr\w*)", re.I
)
VERTEBRAL_UNCERTAIN = re.compile(r"\bsuspect\w*|differential|most likely|either|or (?:a |an )?h[ae]+mangioma", re.I)
PATIENT = "Patient ID"
ACCESSION = "Encrypted Accession Number"
IMAGE = "CancerVerse ID"
LIMIT = 550_000_000

HEMANGIOMA_NAME = r"h[ae]+mangiomas?"
VERTEBRAL_LEVEL = r"(?:[CTLDS]|[BLHSTC]WK)\s*\d{1,2}\b"
VERTEBRA_NAME = r"(?:(?:cervical|thoracic|lumbar|sacral)\s+)?vertebr(?:a|ae|al\s+body)\b"
PRIMARY_ADDON_TERMS = {
    "vertebral_hemangioma": re.compile(
        rf"\b{HEMANGIOMA_NAME}\b\s*(?:\(\s*)?(?:of |in |at )?(?:the )?(?:body of (?:the )?)?"
        rf"(?:{VERTEBRAL_LEVEL}|{VERTEBRA_NAME})|\b(?:vertebral body|{VERTEBRAL_LEVEL})\s+{HEMANGIOMA_NAME}\b",
        re.I,
    ),
    "intraosseous_lipoma": re.compile(
        r"\bintra[- ]?osseous\s+lipomas?\s+(?:in|of)\s+(?:the\s+)?(?:(?:right|left)\s+)?"
        r"(?:femoral|humeral|calcane\w*|acetabul\w*|vertebr\w*)\b", re.I,
    ),
}
NON_FINDINGS_SECTION = re.compile(
    r"\b(?:clinical (?:information|history|indication)|history|indication|reason for (?:exam|referral)|technique)\s*:"
    r".*?(?=\b(?:findings|results?|impression|conclusion|assessment|summary|incidental findings)\s*:|\Z)",
    re.I | re.S,
)
ADDON_AMBIGUITY = re.compile(
    r"\b(?:hepatic|liver|metasta\w+|consistent|typical of|concern\w*|favou?r\w*|compatib\w*|"
    r"postoperative|resect\w*|status post|versus|rule out)\b|\?", re.I,
)
REPORT_DATE = re.compile(
    r"\b(?:\d{1,2}[./-]\d{1,2}[./-](?:19|20)\d{2}|(?:19|20)\d{2}[./-]\d{1,2}[./-]\d{1,2}|"
    r"(?:0?[1-9]|1[0-2])[./-](?:19|20)\d{2})\b"
)
REPORT_IDENTITY_CONFLICT = "same_date_normalized_report_under_different_source_patients"


def eligible_metastasis(report):
    clinical_body = re.sub(
        r"(?:^|\n)\s*(?:CLINICAL INFORMATION|INDICATION|HISTORY):[^\n]*", "", report, flags=re.I
    )
    for match in CLAUSE.split(clinical_body):
        text = match.strip()
        if DIRECT.search(text) and EVIDENCE_SITE.search(text) and not (UNCERTAIN.search(text) or INDICATION.search(text)):
            return True
    return False


def split_for(patient):
    percent = int(digest(["cancerverse-patient-split-v1", patient])[:8], 16) % 100
    return "test" if percent < 10 else "validation" if percent < 20 else "train"


def indexed_exams(metadata):
    groups = defaultdict(list)
    with metadata.open(encoding="utf-8-sig", newline="") as input_file:
        for row in csv.DictReader(input_file):
            require(re.fullmatch(r"CV_\d{8}", row[IMAGE]) and re.fullmatch(r"[A-Za-z0-9_-]+", row[ACCESSION]),
                    "Unsafe image or accession ID")
            groups[row[ACCESSION]].append(row)
    require(len(groups) == 22344 and sum(map(len, groups.values())) == 24422, "Source index inventory changed")
    require(len({r[IMAGE] for rs in groups.values() for r in rs}) == 24422, "Repeated volume ID")
    return groups


def scan(metadata):
    groups = indexed_exams(metadata)
    observations = Counter()
    primary = []
    metastasis = {}
    for accession, entries in groups.items():
        reports = {entry["report"] for entry in entries}
        patients = {entry[PATIENT] for entry in entries}
        primary_term = any(PRIMARY_TERM.search(s) for s in reports)
        bone_term = any(METASTASIS.search(s) for s in reports)
        observations["primary_keyword_exams"] += primary_term
        observations["metastasis_keyword_exams"] += bone_term
        if not (accession in PRIMARY_CURRENT or bone_term):
            continue
        if len(reports) != 1 or len(patients) != 1 or not entries[0][PATIENT]:
            observations["inconsistent_report_or_patient"] += 1
            continue
        report = entries[0]["report"]
        patient = entries[0][PATIENT]
        record = {
            "study_id": accession, "source_patient_group": patient,
            "comparison_present": bool(COMPARISON.search(report)),
            "source_volumes": [{"id": r[IMAGE], "phase": r["phase"]} for r in sorted(entries, key=lambda r: r[IMAGE])],
            "report": report, "report_sha256": hashlib.sha256(report.encode()).hexdigest(),
        }
        if accession in PRIMARY_CURRENT:
            diagnosis, quote = PRIMARY_CURRENT[accession]
            require(PRIMARY_TERM.search(report) and quote in report, "Pinned primary evidence changed")
            primary.append(dict(record, cohort="primary_bone_tumor", source_diagnosis=diagnosis))
        elif eligible_metastasis(report):
            observations["explicit_bone_metastasis_exams"] += 1
            if not record["comparison_present"]:
                observations["current_exam_metastasis_candidates"] += 1
                metastasis[accession] = dict(record, cohort="bone_metastasis")
            else:
                observations["comparison_dependent_metastasis_candidates"] += 1
    require(len(primary) == len(PRIMARY_CURRENT), "Incomplete primary selection")
    return primary, metastasis, dict(observations)


def current_selection(metastasis, count, excluded_patients):
    selected = []
    used_patients = set(excluded_patients)
    if count == 0:
        return []
    ordered = sorted(metastasis.values(), key=lambda r: digest([VERSION, r["study_id"]]))
    for row in ordered:
        patient = row["source_patient_group"]
        if patient in used_patients:
            continue
        selected.append(row)
        used_patients.add(patient)
        if len(selected) >= count:
            break
    return selected


def select_vertebral(metadata, count):
    matches = {}
    with metadata.open(encoding="utf-8-sig", newline="") as input_file:
        for row in csv.DictReader(input_file):
            report = row["report"]
            if not any(VERTEBRAL.search(part) and not (
                INDICATION.search(part) or UNCERTAIN.search(part) or VERTEBRAL_UNCERTAIN.search(part)
            ) for part in CLAUSE.split(report)):
                continue
            key = row[ACCESSION]
            matches[key] = report
    exams = defaultdict(list)
    with metadata.open(encoding="utf-8-sig", newline="") as input_file:
        for row in csv.DictReader(input_file):
            if row[ACCESSION] in matches:
                exams[row[ACCESSION]].append(row)
    qualified = {}
    for key, rows in exams.items():
        report = matches[key]
        patients = {r[PATIENT] for r in rows}
        if len(patients) != 1 or not rows[0][PATIENT] or {r["report"] for r in rows} != {report} or COMPARISON.search(report):
            continue
        qualified[key] = {
            "study_id": key, "source_patient_group": rows[0][PATIENT], "comparison_present": False,
            "source_volumes": [{"id": r[IMAGE], "phase": r["phase"]} for r in sorted(rows, key=lambda r: r[IMAGE])],
            "report": report, "report_sha256": hashlib.sha256(report.encode()).hexdigest(),
            "cohort": "primary_benign_vertebral_hemangioma", "source_diagnosis": "vertebral_hemangioma",
        }
    selected = current_selection(qualified, count, ())
    return selected, {"vertebral_hemangioma_statement_exams": len(matches),
                      "vertebral_hemangioma_current_exam_candidates": len(qualified)}


def load_addon_parents(parent_dir):
    studies = set()
    patients = set()
    ct_digests = set()
    parents = {}
    splits = Counter()
    for version in PRIMARY_ADDON_PARENTS:
        root = parent_dir / version
        manifest_path = root / "manifest.json"
        manifest = read_json(manifest_path)
        require(manifest["version"] == version and manifest["revision"] == REV and
                manifest["metadata_sha256"] == META_SHA, "Parent source or revision mismatch")
        parents[version] = sha(manifest_path)
        parent_studies = set()
        for filename, file_sha in manifest["jsonl_sha256"].items():
            path = root / filename
            require(sha(path) == file_sha, "Parent split file changed")
            split = path.stem.rsplit("-", 1)[-1]
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    exam = json.loads(line)
                    require(exam["study_id"] not in studies, "Repeated parent examination")
                    studies.add(exam["study_id"])
                    parent_studies.add(exam["study_id"])
                    patients.add(exam["source_patient_group"])
                    if exam["cohort"].startswith("primary_") and split != "candidate":
                        splits[split] += 1
        receipts = sorted((root / "studies").glob("*/receipt.json"))
        require({path.parent.name for path in receipts} == parent_studies, "Parent CT receipt inventory changed")
        for path in receipts:
            receipt = read_json(path)
            require(receipt["study_id"] == path.parent.name, "Misbound parent CT receipt")
            ct_digests.update(item["source_sha256"] for item in receipt["volumes"].values())
    return studies, patients, ct_digests, parents, splits


def primary_addon_evidence(report):
    if COMPARISON.search(report):
        return None
    # Mask non-findings sections without joining text across the removed sections.
    findings = NON_FINDINGS_SECTION.sub("\n", report)
    evidence = {}
    for part in CLAUSE.split(findings):
        quote = part.strip()
        if any(rule.search(quote) for rule in (UNCERTAIN, INDICATION, VERTEBRAL_UNCERTAIN, ADDON_AMBIGUITY)):
            continue
        for diagnosis, rule in PRIMARY_ADDON_TERMS.items():
            if rule.search(quote):
                evidence.setdefault(diagnosis, quote)
    return next(iter(evidence.items())) if len(evidence) == 1 else None


def date_normalized_report(report):
    # For identity screening only. Keep the publisher's text verbatim in the data.
    return " ".join(REPORT_DATE.sub("<date>", report.casefold()).split())


def select_primary_addon(groups, excluded_studies, excluded_patients):
    selected = []
    used_patients = set(excluded_patients)
    audit = Counter()
    for study_id, rows in sorted(groups.items()):
        report = rows[0]["report"]
        patient = rows[0][PATIENT]
        if not any(rule.search(report) for rule in PRIMARY_ADDON_TERMS.values()):
            continue
        if study_id in excluded_studies or patient in used_patients:
            audit["existing_exam_or_patient"] += 1
            continue
        if not patient or any((row[PATIENT], row["report"]) != (patient, report) for row in rows):
            audit["inconsistent_report_or_patient"] += 1
            continue
        evidence = primary_addon_evidence(report)
        if evidence is None:
            audit["ambiguous_or_not_current_exam"] += 1
            continue
        diagnosis, quote = evidence
        require(quote in report, "Candidate quote must match original report")
        selected.append({
            "study_id": study_id, "source_patient_group": patient, "comparison_present": False,
            "source_volumes": [{"id": r[IMAGE], "phase": r["phase"]} for r in sorted(rows, key=lambda r: r[IMAGE])],
            "report": report, "report_sha256": hashlib.sha256(report.encode()).hexdigest(),
            "cohort": f"primary_benign_{diagnosis}", "source_diagnosis": diagnosis, "source_quote": quote,
        })
        used_patients.add(patient)
        audit["report_matched_exams"] += 1

    report_patients = defaultdict(set)
    for study_id in excluded_studies:
        row = groups[study_id][0]
        report_patients[date_normalized_report(row["report"])].add(row[PATIENT])
    for row in selected:
        report_patients[date_normalized_report(row["report"])].add(row["source_patient_group"])
    for row in selected:
        if len(report_patients[date_normalized_report(row["report"])]) > 1:
            row["isolation_reason"] = REPORT_IDENTITY_CONFLICT
            audit["report_identity_conflict_candidates"] += 1
    return selected, dict(audit)


def link(identifier):
    return f"{BASE}CancerVerse/{identifier}/ct.nii.gz"


def preflight(identifiers):
    paths = {f"CancerVerse/{identifier}/ct.nii.gz": identifier for identifier in identifiers}
    files = HfApi().get_paths_info(REPO, paths=list(paths), repo_type="dataset", revision=REV, token=False)
    require({file.path for file in files} == set(paths), "Incomplete published CT inventory")
    pins = {}
    for file in files:
        require(file.lfs is not None and 0 < file.size == file.lfs.size <= LIMIT and
                re.fullmatch(r"[0-9a-f]{64}", file.lfs.sha256), "Unexpected LFS object metadata")
        pins[paths[file.path]] = {"bytes": file.lfs.size, "source_sha256": file.lfs.sha256}
    return pins


def deduplicate(selected, pins):
    group_by_hash = defaultdict(set)
    for index, row in enumerate(selected):
        for volume in row["source_volumes"]:
            group_by_hash[pins[volume["id"]]["source_sha256"]].add(index)
    graph = defaultdict(set)
    for component in group_by_hash.values():
        if len(component) > 1:
            for index in component:
                graph[index].update(component - {index})
    skipped = {}
    for index in sorted(graph):
        if index in skipped:
            continue
        members = {index}
        remaining = set(graph[index])
        while remaining:
            next_index = remaining.pop()
            members.add(next_index)
            remaining.update(graph[next_index] - members)
        identities = {(selected[i]["source_patient_group"], selected[i]["cohort"]) for i in members}
        if len(identities) == 1:
            kept = min(members)
            skipped.update({i: "duplicate_within_patient_and_cohort" for i in members - {kept}})
        else:
            skipped.update({i: "duplicate_conflicting_patient_or_cohort" for i in members})
    return ([row for i, row in enumerate(selected) if i not in skipped],
            {selected[i]["study_id"]: reason for i, reason in skipped.items()})


def acquire_volume(work, folder, identifier, pin, client, native_hub, *, ledger=None):
    target = folder / f"{identifier}.nii.gz"
    spool = work / "partial" / f"{identifier}.part"
    if target.exists():
        require(target.stat().st_size == pin["bytes"] and sha(target) == pin["source_sha256"], "Saved CT digest changed")
        return volume_header(target)
    if native_hub and ledger is None and not spool.exists():
        try:
            downloaded = Path(hf_hub_download(
                REPO, f"CancerVerse/{identifier}/ct.nii.gz", repo_type="dataset", revision=REV,
                local_dir=work / "hf-accelerated", token=False, etag_timeout=30,
            ))
            require(downloaded.stat().st_size == pin["bytes"] and sha(downloaded) == pin["source_sha256"],
                    "Native Hub content differs from the pinned LFS object")
            geometry = volume_header(downloaded)
            downloaded.rename(target)
            return geometry
        except (httpx.HTTPError, OSError, ValueError, EOFError, RuntimeError):
            # The public HTTPS path retains independent size/digest checks. It
            # also resumes any byte prefix already acquired by earlier runs.
            pass
    for attempt in range(3):
        existing = spool.stat().st_size if spool.exists() else 0
        require(existing <= pin["bytes"], "Saved byte count is oversized")
        try:
            if existing < pin["bytes"]:
                headers = {"Accept-Encoding": "identity"}
                if existing:
                    headers["Range"] = f"bytes={existing}-"
                reservation = ledger.transfer(identifier, pin["bytes"] - existing) if ledger else nullcontext(None)
                with reservation as consume, client.stream("GET", link(identifier), headers=headers) as result:
                    result.raise_for_status()
                    require(result.headers.get("content-encoding", "identity") == "identity", "Unpinned encoding")
                    expected_range = f"bytes {existing}-{pin['bytes']-1}/{pin['bytes']}"
                    require((existing == 0 and result.status_code == 200) or
                            (existing > 0 and result.status_code == 206 and
                             result.headers.get("content-range") == expected_range), "Unexpected download range")
                    with spool.open("ab") as output:
                        for block in result.iter_raw(chunk_size=CHUNK):
                            if consume:
                                consume(len(block))
                            existing += len(block)
                            require(existing <= pin["bytes"], "Oversized response body")
                            output.write(block)
            require(spool.stat().st_size == pin["bytes"] and sha(spool) == pin["source_sha256"], "LFS digest mismatch")
            geometry = volume_header(spool)
            spool.rename(target)
            return geometry
        except TransferLimit:
            raise
        except (httpx.HTTPError, OSError, ValueError, EOFError):
            if attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))


def acquire_exam(work, stage, row, pins, native_hub, *, ledger=None):
    folder = stage / "studies" / row["study_id"]
    folder.mkdir(exist_ok=True, mode=0o700)
    if ledger is not None and (folder / "receipt.json").is_file():
        saved = read_json(folder / "receipt.json")
        require(saved["study_id"] == row["study_id"] and saved["report_sha256"] == row["report_sha256"]
                and set(saved["volumes"]) == {v["id"] for v in row["source_volumes"]}, "Saved acquisition receipt changed")
        for volume in row["source_volumes"]:
            identifier = volume["id"]
            target = folder / (identifier + ".nii.gz")
            record, source = saved["volumes"][identifier], pins[identifier]
            require(all(record[k] == v for k, v in source.items()) and record["phase"] == volume["phase"]
                    and target.stat().st_size == source["bytes"] and sha(target) == source["source_sha256"],
                    "Saved acquisition bytes, pin or phase changed")
        return saved
    with httpx.Client(follow_redirects=True, timeout=50) as client:
        inventory = {}
        for volume in row["source_volumes"]:
            identifier = volume["id"]
            pin = pins[identifier]
            geometry = acquire_volume(work, folder, identifier, pin, client, native_hub, ledger=ledger)
            inventory[identifier] = {**pin, "phase": volume["phase"], "geometry": geometry}
        receipt = {"study_id": row["study_id"], "report_sha256": row["report_sha256"], "volumes": inventory}
        write_json(folder / "receipt.json", receipt)
        return receipt


def write_subsets(stage, selected, receipts):
    counts = defaultdict(Counter)
    rows = defaultdict(list)
    studies_by_hash = defaultdict(set)
    for key, receipt in receipts.items():
        for item in receipt["volumes"].values():
            studies_by_hash[item["source_sha256"]].add(key)
    duplicates = {key for keys in studies_by_hash.values() if len(keys) > 1 for key in keys}
    for row in selected:
        key = row["study_id"]
        if key not in receipts or key in duplicates:
            continue
        cohort = row["cohort"]
        # Small primary pilot stays grouped. Comparison-dependent full reports
        # are kept for research with their present CT and flagged in the index.
        isolated = row.get("isolation_reason") or (cohort == "primary_bone_tumor" and row["comparison_present"])
        split = ("candidate" if isolated
                 else split_for(row["source_patient_group"]))
        counts[cohort][split] += 1
        images = [f"studies/{key}/{r['id']}.nii.gz" for r in row["source_volumes"]]
        rows[cohort, split].append({**row, "images": images, "data_license": "CC-BY-NC-ND-4.0",
                                    "reference": "publisher_released_deidentified_clinical_report"})
    hashes = {}
    for (cohort, split), records in rows.items():
        path = stage / f"{cohort}-{split}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
        hashes[path.name] = sha(path)
    require(bool(rows), "No complete CT/report pair downloaded")
    return dict(counts), hashes, sorted(duplicates)


def verify_primary_addon(stage, selected, pins, manifest, excluded_studies, excluded_patients, old_ct_digests):
    expected = {row["study_id"]: row for row in selected}
    seen_studies = set()
    seen_patients = set()
    seen_hashes = set(old_ct_digests)
    split_counts = Counter()
    for filename, file_sha in manifest["jsonl_sha256"].items():
        path = stage / filename
        require(sha(path) == file_sha, "Published split file digest mismatch")
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                study_id = row["study_id"]
                patient = row["source_patient_group"]
                source = expected[study_id]
                require(study_id not in (excluded_studies | seen_studies) and
                        patient not in (excluded_patients | seen_patients), "Examination or patient seen twice")
                require(all(row[k] == v for k, v in source.items()) and
                        primary_addon_evidence(row["report"]) == (row["source_diagnosis"], row["source_quote"]),
                        "Published report differs from the pinned clinical source")
                split = "candidate" if source.get("isolation_reason") else split_for(patient)
                require(filename == f"{row['cohort']}-{split}.jsonl", "Invalid patient split or isolation")
                images = [f"studies/{study_id}/{volume['id']}.nii.gz" for volume in source["source_volumes"]]
                receipt = read_json(stage / "studies" / study_id / "receipt.json")
                require(row["images"] == images and receipt["study_id"] == study_id and
                        receipt["report_sha256"] == row["report_sha256"] and
                        set(receipt["volumes"]) == {v["id"] for v in source["source_volumes"]},
                        "Incomplete or misbound examination receipt")
                for volume, image in zip(source["source_volumes"], images, strict=True):
                    pin = pins[volume["id"]]
                    saved = receipt["volumes"][volume["id"]]
                    ct_path = stage / image
                    require(saved["phase"] == volume["phase"] and saved["bytes"] == pin["bytes"] and
                            saved["source_sha256"] == pin["source_sha256"] not in seen_hashes and
                            ct_path.stat().st_size == pin["bytes"] and sha(ct_path) == pin["source_sha256"],
                            "CT phase, digest, or duplicate check failed")
                    seen_hashes.add(pin["source_sha256"])
                seen_studies.add(study_id)
                seen_patients.add(patient)
                split_counts[split] += 1
    require(len(seen_studies) == manifest["complete_downloads"], "Publication omitted a completed examination")
    return {
        "status": "passed", "complete_exams": len(seen_studies), "splits": dict(split_counts),
        "scope": manifest["scope"], "source_bytes": manifest["source_bytes"],
        "source_report_exact_match": len(seen_studies), "exam_volumes_all_present": True,
        "source_ct_sha256_verified": len(seen_hashes - old_ct_digests),
        "source_patient_group_overlap_between_splits": False, "parent_asset_overlap": False,
        "parent_manifest_sha256": manifest["parent_manifest_sha256"],
        "manifest_sha256": sha(stage / "manifest.json"), "framework_preprocessing_verified": False,
    }


def finish_primary_addon(run, publish):
    # The validated directory may already have been renamed when a run stopped.
    validation = read_json(run / "validation.json")
    published_manifest = publish / "manifest.json"
    require(validation["manifest_sha256"] == sha(published_manifest), "Published asset does not match this run")
    manifest = read_json(published_manifest)
    require(manifest["version"] == PRIMARY_ADDON_VERSION and validation["status"] == "passed",
            "Published asset is not a verified primary add-on")
    for path, value in ((publish.with_suffix(".validation.json"), validation), (run / "result.json", manifest)):
        if path.exists():
            require(read_json(path) == value, "Publication receipt has changed")
        else:
            write_json(path, value)
    return manifest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-metadata", type=Path, required=True)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--publish", type=Path, required=True)
    cli.add_argument("--metastasis-exams", type=int, default=80)
    selection_mode = cli.add_mutually_exclusive_group()
    selection_mode.add_argument("--vertebral-only", type=int, default=0, metavar="MAX_EXAMS")
    selection_mode.add_argument("--primary-addon", action="store_true")
    cli.add_argument("--download-limit-gb", type=int, default=18)
    cli.add_argument("--workers", type=int, default=14, choices=range(1, 21))
    cli.add_argument("--native-hub", action="store_true")
    args = cli.parse_args()
    require(0 <= args.metastasis_exams <= 1000 and 0 <= args.vertebral_only <= 1000 and
            args.download_limit_gb > 0, "Invalid acquisition limits")
    args.run.mkdir(parents=True, mode=0o700, exist_ok=True)
    with RunLock(args.run):
        if args.primary_addon and args.publish.exists() and (args.run / "validation.json").exists():
            print(json.dumps(finish_primary_addon(args.run, args.publish), ensure_ascii=False), flush=True)
            return
        require(not args.publish.exists(), "Published research data are immutable")
        require(sha(args.source_metadata) == META_SHA, "Metadata checksum changed")
        stage = args.run / "dataset"
        (args.run / "partial").mkdir(exist_ok=True, mode=0o700)
        stage.mkdir(exist_ok=True, mode=0o700)
        (stage / "studies").mkdir(exist_ok=True, mode=0o700)
        old_ct_digests = set()
        cross_asset_duplicates = {}
        if args.primary_addon:
            excluded_studies, excluded_patients, old_ct_digests, parents, old_splits = load_addon_parents(args.publish.parent)
            selected, audit = select_primary_addon(indexed_exams(args.source_metadata), excluded_studies, excluded_patients)
            version = PRIMARY_ADDON_VERSION
            checkpoint = args.run / "primary-addon-selection.json"
            fingerprint = digest([version, PRIMARY_ADDON_RULES, META_SHA, parents, sorted(old_ct_digests), selected])
            if checkpoint.exists():
                require(read_json(checkpoint)["fingerprint"] == fingerprint, "Primary add-on selection changed on resume")
            else:
                write_json(checkpoint, {"fingerprint": fingerprint, "exam_count": len(selected)})
        elif args.vertebral_only:
            selected, audit = select_vertebral(args.source_metadata, args.vertebral_only)
            version = "cancerverse-vertebral-hemangioma-nc-v1"
        else:
            prim, pool_rows, audit = scan(args.source_metadata)
            others = current_selection(pool_rows, args.metastasis_exams, {x["source_patient_group"] for x in prim})
            selected = prim + others
            version = VERSION
        identifiers = [item["id"] for row in selected for item in row["source_volumes"]]
        print(f"Selected exams: {dict(Counter(r['cohort'] for r in selected))}", flush=True)
        pins_path = args.run / "lfs-download-index-v2.json"
        if pins_path.exists():
            pins = read_json(pins_path)
            require(set(pins) == set(identifiers), "Run selection changed after preflight")
        else:
            pins = preflight(identifiers)
            write_json(pins_path, pins)
        if args.primary_addon:
            cross_asset_duplicates = {
                row["study_id"]: "identical_ct_in_existing_asset" for row in selected
                if any(pins[v["id"]]["source_sha256"] in old_ct_digests for v in row["source_volumes"])
            }
            selected = [row for row in selected if row["study_id"] not in cross_asset_duplicates]
        selected, source_duplicates = deduplicate(selected, pins)
        source_duplicates.update(cross_asset_duplicates)
        pins = {volume["id"]: pins[volume["id"]] for row in selected for volume in row["source_volumes"]}
        selected_keys = {row["study_id"] for row in selected}
        write_json(args.run / "selection-v2.json", {"selected": sorted(selected_keys),
                                                     "source_duplicates": source_duplicates})
        for saved in (stage / "studies").iterdir():
            if saved.name not in selected_keys:
                isolated = args.run / "isolated"
                isolated.mkdir(exist_ok=True, mode=0o700)
                saved.rename(isolated / saved.name)
        total = sum(entry["bytes"] for entry in pins.values())
        require(total <= args.download_limit_gb * 1_000_000_000, "Selected CT payload exceeds configured limit")
        print(f"{len(pins)} published CT volumes, {total} bytes", flush=True)
        receipts = {}
        failed = {}
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            jobs = {executor.submit(acquire_exam, args.run, stage, row, pins, args.native_hub): row for row in selected}
            for future in as_completed(jobs):
                key = jobs[future]["study_id"]
                try:
                    receipts[key] = future.result()
                    print(f"Verified {len(receipts)}/{len(jobs)} exams", flush=True)
                except (httpx.HTTPError, OSError, EOFError, ValueError) as exc:
                    failed[key] = f"{type(exc).__name__}: {exc}"
                    print(f"Incomplete exam {key}: {type(exc).__name__}", flush=True)
        counts, hashes, duplicates = write_subsets(stage, selected, receipts)
        manifest = {
            "status": "partial", "version": version, "target_exams": 1000,
            "source": REPO, "revision": REV, "license": "CC-BY-NC-ND-4.0",
            "scope": "local_noncommercial_research", "metadata_sha256": META_SHA,
            "source_exam_count": 22344, "source_volume_count": 24422,
            "clinical_report_provenance": "publisher-released deidentified clinical text; source-language fidelity unknown",
            "eligibility_rules": "direct_bone_site_and_report_uncertainty_v2",
            "audit": audit, "cohort_counts": counts, "selected_exam_count": len(selected),
            "complete_downloads": len(receipts), "download_failures": failed,
            "upstream_exact_duplicate_exams": source_duplicates,
            "exact_duplicate_exam_ids": duplicates, "jsonl_sha256": hashes,
            "source_bytes": sum(item["bytes"] for rec in receipts.values() for item in rec["volumes"].values()),
            "framework_preprocessing_verified": False, "independent_medical_validation": False,
        }
        if args.primary_addon:
            added = Counter()
            for by_split in counts.values():
                added.update({split: count for split, count in by_split.items() if split != "candidate"})
            total_splits = old_splits + added
            manifest.update(eligibility_rules=PRIMARY_ADDON_RULES, parent_manifest_sha256=parents,
                            primary_current_exam_splits_before=dict(old_splits),
                            primary_current_exam_splits_added=dict(added),
                            primary_current_exam_splits_total=dict(total_splits),
                            primary_current_exam_shortfall=max(0, 1000 - total_splits.total()))
        write_json(stage / "manifest.json", manifest)
        if args.primary_addon:
            validation = verify_primary_addon(stage, selected, pins, manifest, excluded_studies, excluded_patients,
                                              old_ct_digests)
            write_json(args.run / "validation.json", validation)
        if args.primary_addon:
            cohort_description = (
                "本批收录明确描述椎体血管瘤或骨内脂肪瘤的当前 CT 检查。"
                "去除日期差异后全文相同但来源患者标识不同的检查单列为身份待核候选。"
                "报告筛选阶段已处理本批候选元数据，本批测试行作为扩展测试，原冻结分区单独保留。\n\n"
            )
        else:
            cohort_description = (
                "原发骨肿瘤与骨转移分开统计。原发样本含恶性和偶见良性肿瘤，"
                "需要既往影像比较的子集留作候选。骨转移使用本次扫描存在的部位和形态证据筛选。"
            )
        (stage / "DATA_CARD.md").write_text(
            "# CancerVerse 骨肿瘤 CT 报告配对\n\n"
            "按发布者检查号关联同次检查全部已发布 CT 期相及去标识报告。"
            "逐文件核对上游 LFS SHA256，并完整解码 NIfTI 校验体素载荷。"
            "发布方的报告文本逐字保留，各中心原始语言及翻译处理的细节尚待证实。\n\n"
            + cohort_description +
            "分区按来源患者标识确定，模型三维训练预处理及独立医学复核待完成。\n\n"
            "本包在本机用于非商业项目测试和自研。源数据许可为 CC BY-NC-ND 4.0，"
            "保留原数据与出处，不对外分发本项目衍生包。\n\n"
            "[发布者数据页](https://huggingface.co/datasets/BodyMaps/CancerVerse) · "
            "[原论文](https://papers.miccai.org/miccai-2026/paper/0562_paper.pdf)\n", encoding="utf-8")
        stage.rename(args.publish)
        if args.primary_addon:
            finish_primary_addon(args.run, args.publish)
        else:
            write_json(args.run / "result.json", manifest)
        print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
