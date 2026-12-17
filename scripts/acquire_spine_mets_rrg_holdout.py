"""Freeze patient-level Spine-Mets CT/SEG RRG holdouts before downloading."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from acquire_myeloma_rrg_holdout import acquire, file_digest, require, series_pin
from finetune_data_lab.storage import RunLock, digest, read_json, write_json


PROJECT = Path(__file__).resolve().parents[1]
VERSION = "spine-mets-rrg-holdout-v1"
COLLECTION = "spine_mets_ct_seg"
DOI = "10.7937/kh36-ds04"
SOURCE = "https://www.cancerimagingarchive.net/collection/spine-mets-ct-seg/"
SHEET = "xl/worksheets/sheet2.xml"
PARTITIONS = ("validation", "test")
LEVEL = r"(?:C[1-7]|T(?:1[0-2]|[1-9])|L[1-5]|S1)"
CLASS = {"blastic": "osteoblastic", "lytic": "osteolytic", "mixed": "mixed"}
COLUMNS = dict(zip("IJK", CLASS, strict=True))
SECTION = re.compile(r"(blastic|lytic|mixed)\s+lesions?\b|hemangioma\s*\(noncancerous tumor\)", re.I)
PROBE = PROJECT.parent / "datasets/benchmarks/spine-mets-original-probe-v1"
DEFAULT_INDEX = PROJECT / "runs/bone-rrg-alternate-sources-20261122/spine_mets_ct_seg-idc-index.parquet"
DEFAULT_SEG_INDEX = PROJECT / "runs/myeloma-rrg-holdout-v1/seg_index.parquet"


def clinical_rows(path):
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(path) as archive:
        strings = ["".join(item.itertext()) for item in ET.fromstring(
            archive.read("xl/sharedStrings.xml")).findall("x:si", ns)] if "xl/sharedStrings.xml" in archive.namelist() else []
        sheet = ET.fromstring(archive.read(SHEET))
    for row in sheet.findall("x:sheetData/x:row", ns):
        n = int(row.attrib["r"])
        values = {}
        for cell in row.findall("x:c", ns):
            key = cell.attrib["r"]
            col = key.removesuffix(str(n))
            if col not in "AHIJKL" or len(col) != 1:
                continue
            value = cell.findtext("x:v", namespaces=ns)
            if cell.get("t") == "s" and value is not None:
                value = strings[int(value)]
            if cell.get("t") == "inlineStr":
                value = "".join(cell.find("x:is", ns).itertext())
            values[col] = value
        if n == 1:
            require([values[k] for k in "AHIJKL"] == ["Case", "Vertebrae with Lesions", "Blastic", "Lytic",
                    "Mixed", "Comments/Fractures"], "Unexpected original clinical sheet header")
        elif any(values.values()):
            require(re.fullmatch(r"\d{5}", values.get("A") or ""), "Invalid source patient ID")
            yield n, values


def levels(text):
    text = text or ""
    found = re.findall(rf"\b{LEVEL}\b", text)
    rest = re.sub(rf"\b(?:{LEVEL}|and|small)\b|[\s,;.:]", "", text, flags=re.I)
    require(not rest and len(found) == len(set(found)), "Unrecognized or repeated source level")
    return set(found)


def annotation(values):
    description = (values.get("H") or "").strip()
    typed = {kind: levels(values.get(col)) for col, kind in COLUMNS.items()}
    if description == "No lesions observed":
        require(not any(typed.values()) and not values.get("L"), "Negative source statement has conflicting fields")
        return {}
    sections = list(SECTION.finditer(description))
    require(sections and not description[:sections[0].start()].strip(), "Unrecognized lesion description")
    described = defaultdict(set)
    for marker, end in zip(sections, [m.start() for m in sections[1:]] + [len(description)], strict=True):
        section_levels = levels(description[marker.end():end])
        if marker.group(1):
            described[marker.group(1).lower()].update(section_levels)
    require(all(described[k] == v for k, v in typed.items()), "Source lesion morphology fields disagree")
    labels = {level: CLASS[k] for k, values in typed.items() for level in values}
    require(labels and len(labels) == sum(map(len, typed.values())), "Missing or conflicting vertebral involvement")
    return labels


def freeze(run, index, seg_index, clinical, dev_contract):
    import pyarrow.parquet as pq

    patients = defaultdict(list)
    for row in pq.read_table(index).to_pylist():
        require(row["collection_id"] == COLLECTION and row["source_DOI"] == DOI, "Unexpected collection")
        patients[row["PatientID"]].append(row)
    seg_uids = [r["SeriesInstanceUID"] for rows in patients.values() for r in rows if r["Modality"] == "SEG"]
    links = {r["SeriesInstanceUID"]: r for r in pq.read_table(seg_index,
             filters=[("SeriesInstanceUID", "in", seg_uids)]).to_pylist()}
    dev = set(read_json(dev_contract)["selected_source_patients"])
    require(dev == {"12196", "14089"}, "Development exposure list differs from the published probe")
    rows = list(clinical_rows(clinical))
    require(len(rows) == len(patients) == len(links) == 55 and {r["A"] for _, r in rows} == set(patients),
            "Source clinical and index cohorts differ")
    cohort, excluded = [], []
    for n, values in rows:
        patient = values["A"]
        if patient in dev:
            excluded.append({"patient": patient, "reason": "previously_exposed_development"})
            continue
        try:
            labels = annotation(values)
        except ValueError as exc:
            excluded.append({"patient": patient, "clinical_row": n, "reason": str(exc)})
            continue
        series = patients[patient]
        ct, = (r for r in series if r["Modality"] == "CT")
        seg, = (r for r in series if r["Modality"] == "SEG")
        link = links[seg["SeriesInstanceUID"]]
        require(len(series) == 2 and ct["StudyInstanceUID"] == seg["StudyInstanceUID"]
                and link["segmented_SeriesInstanceUID"] == ct["SeriesInstanceUID"]
                and link["SegmentationType"] == "BINARY"
                and link["SegmentedPropertyCategory_CodeMeanings"] == ["Anatomical Structure"],
                "CT/SEG index linkage or semantics differ")
        anatomy = sorted(link["SegmentedPropertyType_CodeMeanings"])
        indexed = {label.split()[0] for label in anatomy if re.fullmatch(rf"{LEVEL} vertebra", label)}
        if missing := labels.keys() - indexed:
            excluded.append({"patient": patient, "clinical_row": n, "reason": "positive_levels_missing_from_seg_index",
                             "missing_levels": sorted(missing)})
            continue
        cohort.append({"patient": patient, "exam": "spine-mets-" + patient, "study_uid": ct["StudyInstanceUID"],
                       "ct": series_pin(ct, max_instances=2500), "seg": series_pin(seg), "indexed_segment_meanings": anatomy,
                       "clinical_row": n, "clinical_cells": values, "level_labels": labels})
    for positive in (True, False):
        group = sorted((r for r in cohort if bool(r["level_labels"]) == positive),
                       key=lambda r: digest([VERSION, r["patient"]]))
        for i, case in enumerate(group):
            case["split"] = PARTITIONS[i % 2]
    inputs = {key: {"path": str(path.resolve()), "sha256": file_digest(path)} for key, path in
              (("series_index", index), ("seg_index", seg_index), ("clinical_xlsx", clinical), ("development_contract", dev_contract))}
    plan = {"version": VERSION, "collection": COLLECTION, "doi": DOI, "source_url": SOURCE, "source_version": "TCIA v1 (2024-09-25)",
            "license": "CC BY 4.0", "clinical_sheet": SHEET, "source_patients": len(patients), "inputs": inputs,
            "split_policy": "fixed patient hash balanced by source lesion status, prior development removed before assignment",
            "known_development_patients": sorted(dev), "excluded_before_download": excluded, "cohort": cohort}
    path = run / "selection.json"
    if path.exists():
        require(read_json(path) == plan, "Frozen cohort drift")
    else:
        write_json(path, plan)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX,
                        help="Spine-Mets IDC series index (defaults to the frozen v1 input)")
    parser.add_argument("--seg-index", type=Path, default=DEFAULT_SEG_INDEX,
                        help="IDC SEG index (defaults to the frozen v1 input)")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--workers", type=int, default=192)
    parser.add_argument("--case-workers", type=int, default=8)
    parser.add_argument("--objects-per-series", type=int, default=24)
    args = parser.parse_args()
    with RunLock(args.run):
        plan = freeze(args.run, args.index, args.seg_index,
                      PROBE / "source-metadata/spine-clinical.xlsx", PROBE / "contract.json")
        cohort = plan["cohort"]
        print({"planned": dict(Counter(r["split"] for r in cohort)),
               "excluded": dict(Counter(r["reason"] for r in plan["excluded_before_download"])),
               "indexed_bytes": sum(case[k]["index_byte_estimate"] for case in cohort for k in ("ct", "seg"))}, flush=True)
        if args.download:
            result = asyncio.run(acquire(args.run, plan, workers=args.workers, case_workers=args.case_workers,
                                         limit=0, prefer_mirror=True, objects_per_series=args.objects_per_series))
            print(result, flush=True)


if __name__ == "__main__":
    main()
