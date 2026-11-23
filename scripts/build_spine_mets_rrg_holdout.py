"""Build full CT and vertebral-level RRG references for the frozen Spine-Mets split."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import re
import shutil
import tempfile

import nibabel as nib
import numpy as np
import pydicom

from acquire_spine_mets_rrg_holdout import (LEVEL, PARTITIONS, PROJECT, PROBE, SHEET, SOURCE, VERSION,
                                          annotation, clinical_rows, file_digest, require)
from build_myeloma_rrg_holdout import check_volume, jsonl, nifti
from finetune_data_lab import spine_geometry, spine_reference
from finetune_data_lab.fracatlas_benchmark import _publish
from finetune_data_lab.storage import RunLock, digest, read_json, write_json


TASK = "Write Findings and Impression about vertebral metastatic involvement on this spine CT."
SCOPE = "vertebral_metastatic_involvement_from_source_annotations"
MASK_SCOPE = "whole_affected_vertebrae_reference_only"
POSITIVE = "source_annotated_vertebral_metastatic_involvement"
CONTROL = "source_no_vertebral_lesions_observed"
POSITION_POINTER = 0x00200032
BENCHMARKS = PROJECT.parent / "datasets/benchmarks"
RELEASE = BENCHMARKS / VERSION


def findings_impression(level_labels):
    if not level_labels:
        return ("No vertebral lesions were observed in the source assessment of this CT.",
                "No vertebral lesions identified within the scope of the source assessment.")
    ordered = sorted(level_labels, key=lambda value: ("CTLS".index(value[0]), int(value[1:])))
    grouped = {kind: [level for level in ordered if level_labels[level] == kind]
               for kind in ("osteolytic", "osteoblastic", "mixed") if kind in level_labels.values()}
    findings = " ".join(f"{kind.capitalize()} vertebral involvement at {', '.join(levels)}."
                        for kind, levels in grouped.items())
    morphologies = ["mixed lytic and blastic" if kind == "mixed" else kind for kind in grouped]
    distribution = f"at {', '.join(ordered)}" if len(ordered) <= 3 else f"at {len(ordered)} vertebral levels"
    impression = f"Vertebral metastatic involvement {distribution} with {' and '.join(morphologies)} morphology."
    return findings, impression


def source_audit(source, case, pin):
    require(pin["case"] == case and set(pin["objects"]) == {"ct", "seg"}, "Acquisition receipt differs from frozen patient")
    acquired = {}
    for kind, objects in pin["objects"].items():
        require(len(objects) == case[kind]["instance_count"] and len({item["name"] for item in objects}) == len(objects),
                "Incomplete or duplicate acquisition inventory")
        for item in objects:
            name = item["name"]
            require(re.fullmatch(r"[a-zA-Z0-9.-]+\.dcm", name), "Unsafe acquisition object name")
            acquired[kind + "/" + name] = {k: item[k] for k in ("sha256", "bytes")}
    seg, = pin["objects"]["seg"]
    seg_path = source / "seg" / seg["name"]
    expected = {"patient_id": case["patient"], "study_uid": case["study_uid"], "ct_series_uid": case["ct"]["series_uid"],
                "seg_series_uid": case["seg"]["series_uid"], "ct_instance_count": case["ct"]["instance_count"]}
    audit = spine_geometry.diagnose_patient(source / "ct", seg_path, expected)
    require(audit["geometry_verified"] and audit["input_manifest"]["files"] == acquired,
            "Audited source bytes differ from immutable acquisition receipt")
    # Prior development confirmed malformed position ordinals. Only exact native SOP/geometry
    # mapping can bypass those ordinals for this derived, evaluation-only representation.
    require(all(issue["dimension_index_pointer"] == POSITION_POINTER for issue in audit["dimension_index_issues"]),
            "SEG dimension conflict also affects segment identity")
    return audit, seg_path


def ct_volume(source, audit):
    ct = audit["ct"]
    depth, height, width = ct["instance_count"], ct["rows"], ct["columns"]
    rows = ct["slices"]
    integral = all(r["rescale_slope"].is_integer() and r["rescale_intercept"].is_integer()
                   and -32768 <= r["rescaled_range"][0] <= r["rescaled_range"][1] <= 32767 for r in rows)
    volume = np.empty((depth, height, width), dtype=np.int16 if integral else np.float64)
    for index, row in enumerate(rows):
        ds = pydicom.dcmread(source / row["path"])
        require(str(ds.SOPInstanceUID) == row["sop_uid"] and index == row["slice_index"], "CT slice/reference order differs")
        plane = ds.pixel_array.astype(np.float64) * row["rescale_slope"] + row["rescale_intercept"]
        require(hashlib.sha256(f"ct-rescaled-f64le-1\0{width}\0{height}\0".encode() +
                               plane.astype("<f8", copy=False).tobytes()).hexdigest() == row["rescaled_pixels_sha256"],
                "CT rescaled values differ from native-pixel audit")
        volume[index] = plane
    grid = {"affine_lps_xyz": ct["affine_column_row_slice_to_lps_mm"], "stored_slope": 1.0, "stored_intercept": 0.0}
    return volume, grid


def anatomy(seg_path, audit, case, shape):
    seg = pydicom.dcmread(seg_path)
    segments = {}
    for item in seg.SegmentSequence:
        code, = item.SegmentedPropertyTypeCodeSequence
        category, = item.SegmentedPropertyCategoryCodeSequence
        match = re.fullmatch(rf"({LEVEL}) vertebra", str(code.CodeMeaning))
        require(match and str(category.CodeMeaning) == "Anatomical Structure"
                and str(code.CodeMeaning) == str(item.SegmentLabel), "DICOM SEG does not bind a unique whole-vertebra label and code")
        level = match.group(1)
        require(level not in segments, "Duplicate segmented vertebral level")
        segments[level] = int(item.SegmentNumber)
    require(sorted(f"{level} vertebra" for level in segments) == case["indexed_segment_meanings"],
            "DICOM vertebral labels differ from the pinned SEG index")
    labels = annotation(case["clinical_cells"])
    require(labels == case["level_labels"] and labels.keys() <= segments.keys(), "Clinical phenotype or SEG coverage differs")
    selected = {segments[level]: level for level in labels}
    if not selected:
        return None, [], segments
    mask = np.zeros(shape, dtype=np.uint8)
    volume_counts = defaultdict(int)
    planes = defaultdict(list)
    boundaries = set()
    frames = seg.pixel_array
    if frames.ndim == 2:
        frames = frames[np.newaxis]
    raw_height, raw_width = frames.shape[1:]
    depth, height, width = shape
    for row, plane in zip(audit["seg"]["frames"], frames, strict=True):
        level = selected.get(row["segment_number"])
        if level is None:
            continue
        mapped = spine_reference._remap(plane, row["grid_mapping"], height, width)
        require(hashlib.sha256(f"seg-binary-u8-1\0{raw_width}\0{raw_height}\0".encode() + plane.tobytes()).hexdigest()
                == row["binary_pixels_sha256"] and
                hashlib.sha256(f"seg-mapped-ct-binary-u8-1\0{width}\0{height}\0".encode() + mapped.tobytes()).hexdigest()
                == row["mapped_ct_binary_pixels_sha256"], "SEG original or CT-aligned frame differs from source audit")
        if row["segmented_pixels"]:
            z = row["source_ct_slice_index"]
            mask[z] |= mapped
            volume_counts[level] += row["segmented_pixels"]
            planes[level].append(z)
            if z in (0, depth - 1) or mapped[[0, -1]].any() or mapped[:, [0, -1]].any():
                boundaries.add(level)
    require(set(volume_counts) == set(labels), "A reported positive vertebra has no nonempty paired mask")
    by_number = {item["segment_number"]: item for item in audit["segments"]}
    details = [{"level": level, "morphology": labels[level], "source_seg_segment_number": segments[level],
                "whole_vertebra_mask_voxels": volume_counts[level], "first_ct_slice_index": min(planes[level]),
                "last_ct_slice_index": max(planes[level]), "mask_touches_ct_volume_boundary": level in boundaries}
               for level in sorted(labels, key=lambda value: segments[value])]
    require(all(item["whole_vertebra_mask_voxels"] == by_number[item["source_seg_segment_number"]]["segmented_voxels"]
                for item in details), "Derived per-level mask counts differ from the audit")
    return mask, details, segments


def evaluate_case(output, source, case, *, writing):
    pin = read_json(source / "receipt.json")
    audit, seg_path = source_audit(source, case, pin)
    ct, grid = ct_volume(source, audit)
    mask, details, segments = anatomy(seg_path, audit, case, ct.shape)
    for name, array in (("ct.nii.gz", ct), ("affected-vertebrae.nii.gz", mask)):
        path = output / name
        if array is None:
            require(not path.exists(), "Unexpected mask for source-scoped negative control")
            continue
        volume = nifti(array, grid, label=name != "ct.nii.gz")
        if writing:
            nib.save(volume, path)
        check_volume(path, volume)
    findings, impression = findings_impression(case["level_labels"])
    prefix = "cases/" + case["exam"]
    label = {"exam_id": case["exam"], "patient_id": case["patient"], "split": case["split"], "modality": "CT",
             "disease_scope": "vertebral_bone_metastases", "reference_status": POSITIVE if details else CONTROL,
             "report_basis": SCOPE, "source_original_report_available": False,
             "source": {"collection_doi": "10.7937/kh36-ds04", "sheet": SHEET, "row": case["clinical_row"],
                        "original_cells": case["clinical_cells"], **audit["source"]},
             "annotation_coverage": "source_typed_levels_only" if details else "explicit_source_no_lesions_observed",
             "anatomical_segment_numbers": segments, "annotation_type": MASK_SCOPE,
             "lesion_contour_available": False, "affected_levels": details,
             "paired_ct_instances": audit["ct"]["instance_count"], "paired_seg_frames": audit["seg"]["frame_count"],
             "source_dimension_index_issues": len(audit["dimension_index_issues"]),
             "whole_vertebrae_mask": f"{prefix}/affected-vertebrae.nii.gz" if details else None}
    report = {"exam_id": case["exam"], "patient_group": case["patient"], "split": case["split"],
              "input": {"image": f"{prefix}/ct.nii.gz", "modality": "CT", "prompt": TASK},
              "output": {"findings": findings, "impression": impression,
                         "report": f"Findings: {findings}\nImpression: {impression}"},
              "reference_labels": f"{prefix}/labels.json"}
    receipt = {"exam_id": case["exam"], "patient_group": case["patient"], "split": case["split"],
               "study_uid": case["study_uid"], "ct_series_uid": audit["source"]["ct_series_uid"],
               "seg_series_uid": audit["source"]["seg_series_uid"], "seg_sop_uid": audit["seg"]["sop_uid"],
               "ct_sop_uids": [r["sop_uid"] for r in audit["ct"]["slices"]],
               "ct_rescaled_fingerprint": digest([r["rescaled_pixels_sha256"] for r in audit["ct"]["slices"]]),
               "reference_status": label["reference_status"], "seg_frames": audit["seg"]["frame_count"],
               "ct_slices": audit["ct"]["instance_count"], "geometry_and_voxels_verified": True,
               "report_and_labels_verified": True, "audit_sha256": digest(audit)}
    for name, content in (("labels.json", label), ("report.json", report), ("pairing.json", receipt), ("geometry.json", audit)):
        if writing:
            write_json(output / name, content)
        require(read_json(output / name) == content, f"Replayed {name} differs from its source")
    return receipt


def copy_raw(root, run, case):
    source = run / "raw" / case["exam"]
    target = root / "raw" / case["exam"]
    if target.exists():
        return target
    # Stage in the same filesystem as the version and expose only a complete raw case.
    with tempfile.TemporaryDirectory(prefix=".raw-", dir=target.parent) as stage:
        copy = Path(stage) / case["exam"]
        shutil.copytree(source, copy)
        _publish(copy, target)
    return target


def prepare(root, run, case, frozen):
    source = run / "raw" / case["exam"]
    if not (source / "receipt.json").is_file():
        return None
    fingerprint = digest([frozen, file_digest(source / "receipt.json"),
                          file_digest(Path(__file__)), spine_geometry.diagnosis_contract()])
    target = root / "cases" / case["exam"]
    if target.exists():
        result = read_json(target / "build.json")
        require(result["fingerprint"] == fingerprint, "Previously built case uses a different revision or source receipt")
        return result
    rejection = root / "rejected" / (case["exam"] + ".json")
    if rejection.exists():
        previous = read_json(rejection)
        if previous["fingerprint"] == fingerprint:
            return previous
    raw = copy_raw(root, run, case)
    with tempfile.TemporaryDirectory(prefix=".case-", dir=target.parent) as stage:
        output = Path(stage) / case["exam"]
        output.mkdir()
        try:
            receipt = evaluate_case(output, raw, case, writing=True)
        except ValueError as exc:
            result = {"status": "quarantined", "exam_id": case["exam"], "split": case["split"],
                      "reason": str(exc), "fingerprint": fingerprint}
            write_json(rejection, result)
            print(f"QUARANTINED {case['exam']} {exc}", flush=True)
            return result
        result = {"status": "passed", "fingerprint": fingerprint, "receipt": receipt}
        write_json(output / "build.json", result)
        _publish(output, target)
        rejection.unlink(missing_ok=True)
    print(f"PAIRED {case['split']} {case['exam']} ({receipt['ct_slices']} slices, {receipt['seg_frames']} SEG frames)", flush=True)
    return result


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def files(root):
    return {p.relative_to(root).as_posix(): {"sha256": file_digest(p), "bytes": p.stat().st_size}
            for p in sorted(root.rglob("*")) if p.is_file() and p.name != "manifest.json"}


def finish(root, run, plan, results, workers):
    acquisition = read_json(run / "acquisition.json")
    missing = [case for case, result in zip(plan["cohort"], results, strict=True) if result is None]
    require(all(case["exam"] in acquisition["failures"] for case in missing), "Acquisition still in progress or lacks a failure receipt")
    pairs = [(case, result["receipt"]) for case, result in zip(plan["cohort"], results, strict=True)
             if result is not None and result["status"] == "passed"]
    rejects = [{k: v for k, v in result.items() if k != "fingerprint"} for result in results
               if result is not None and result["status"] == "quarantined"]
    rejects.extend({"exam_id": r["exam"], "split": r["split"], "reason": acquisition["failures"][r["exam"]],
                    "status": "acquisition_failed"} for r in missing)
    # Quarantine all members of an exact duplicate group. Never reassign a frozen patient.
    seen = defaultdict(set)
    for _, receipt in pairs:
        for key in ("patient_group", "study_uid", "ct_series_uid", "seg_series_uid", "seg_sop_uid", "ct_rescaled_fingerprint"):
            seen[(key, receipt[key])].add(receipt["exam_id"])
        for sop_uid in receipt["ct_sop_uids"]:
            seen[("ct_sop_uid", sop_uid)].add(receipt["exam_id"])
    duplicates = set().union(*(members for members in seen.values() if len(members) > 1))
    rejects.extend({"exam_id": case["exam"], "split": case["split"], "status": "quarantined",
                    "reason": "duplicate_source_identity_or_exact_ct_volume"} for case, _ in pairs if case["exam"] in duplicates)
    pairs = [(case, receipt) for case, receipt in pairs if case["exam"] not in duplicates]
    dev = plan["known_development_patients"]
    require(not {case["patient"] for case, _ in pairs}.intersection(dev), "Development patient leaked into holdout")
    counters = {split: dict(Counter(receipt["reference_status"] for case, receipt in pairs if case["split"] == split))
                for split in PARTITIONS}
    sizes = {split: sum(status.values()) for split, status in counters.items()}
    require(all(sizes.values()), "Cannot deliver an empty validation or test partition")
    clinical = root / "reference" / "spine-clinical.xlsx"
    clinical.parent.mkdir(exist_ok=True)
    shutil.copyfile(plan["inputs"]["clinical_xlsx"]["path"], clinical)
    require(file_digest(clinical) == plan["inputs"]["clinical_xlsx"]["sha256"], "Source clinical table changed after freeze")
    rows = dict(clinical_rows(clinical))
    with ThreadPoolExecutor(workers) as pool:
        def replay(pair):
            case, original = pair
            require(rows[case["clinical_row"]] == case["clinical_cells"], "Original clinical row differs from frozen labels")
            replayed = evaluate_case(root / "cases" / case["exam"], root / "raw" / case["exam"], case, writing=False)
            require(replayed == original, "Case pairing receipt differs on full replay")
            print(f"REPLAYED {case['split']} {case['exam']}", flush=True)
        list(pool.map(replay, pairs))
    for item in rejects:
        # The immutable run retains rejected source files and checkpoints. Only validated cases are public assets.
        for subdir in ("cases", "raw"):
            path = root / subdir / item["exam_id"]
            if path.exists():
                shutil.rmtree(path)
    for split in PARTITIONS:
        cohort = [case for case, _ in pairs if case["split"] == split]
        for kind in ("report", "labels"):
            name = f"{split}{'-labels' if kind == 'labels' else ''}.jsonl"
            path = root / name
            items = [read_json(root / "cases" / case["exam"] / (kind + ".json")) for case in cohort]
            path.write_text(jsonl(items), encoding="utf-8")
            require(records(path) == items, "Published JSONL rows differ from validated case records")
    write_json(root / "selection.json", plan)
    write_json(root / "rejections.json", plan["excluded_before_download"] + rejects)
    summary = {"release": VERSION, "status": "complete" if not rejects else "partial", "source": SOURCE,
               "sizing_unit": "one source patient with one complete CT series", "splits": {**sizes, "train": 0},
               "source_lesion_status_by_split": counters, "frozen_candidates": len(plan["cohort"]),
               "source_ct_instances": sum(r["ct_slices"] for _, r in pairs),
               "source_seg_frames": sum(r["seg_frames"] for _, r in pairs),
               "development_patients_excluded": len(dev), "excluded_before_download": len(plan["excluded_before_download"]),
               "quarantined_after_freeze": len(rejects), "ct_mask_report_pairings_replayed": len(pairs),
               "patient_overlap_between_splits": 0, "exact_ct_overlap_between_splits": 0,
               "has_genuine_lesion_contours": False, "native_seg_rewritten": False, "clinical_validation_performed": False,
               "framework_preprocessing_validated": False, "training_started": False, "model_calls": 0}
    card = f"""# Spine-Mets CT RRG Evaluation v1

This holdout uses [TCIA Spine-Mets-CT-SEG v1]({SOURCE}), DOI 10.7937/kh36-ds04, licensed CC BY 4.0. One row represents one complete released CT series and one source patient. This release covers secondary vertebral involvement in a cancer cohort. It is intended for independent patient-level assessment against source annotations within this collection.

| Split | Patients and CT exams | Annotated positive | Source reported no observed vertebral lesions |
| --- | ---: | ---: | ---: |
"""
    for split in PARTITIONS:
        card += f"| {split} | {sizes[split]} | {counters[split].get(POSITIVE, 0)} | {counters[split].get(CONTROL, 0)} |\n"
    card += f"""
Two development patients were excluded before assignment. The assignment is frozen before download. There are zero training rows. Rejections and the source metadata selection are included. Across datasets, patient identity cannot be established from these source pseudonyms.

The reference Findings and Impression are deterministic renderings of the typed vertebral lesion fields in the original clinical worksheet. They cover source-recorded levels and osteolytic, osteoblastic or mixed morphology. The control statement is scoped to the original CT assessment. Broader metastatic status, other findings, original radiology prose, and clinical diagnosis are outside the evaluation scope.

Model input is the complete CT volume. The original SEG, source table, report evidence and labels are evaluation references. For positives, `affected-vertebrae.nii.gz` is the union of the whole-vertebra segments of the reported levels. Source anatomy masks also exist for controls, whose report has no affected-vertebra mask. Mask voxels and voxel counts describe anatomical regions. Tumor contours and tumor volumes are unavailable. The source applies no negative labels to unannotated voxels.

Every delivered case passed source object checks, direct SOP and geometric alignment, NIfTI voxel and affine replay, and clinical source row and report replay. Some SEG position ordinals contradict the referenced positions. The original SEG bytes and the conflict details are preserved. The derived mask is reconstructed using exact pixel-grid mapping from the referenced CT SOP instance and physical position. No source DICOM was repaired. Three-dimensional framework preprocessing and clinical validation are outside this receipt.
"""
    (root / "DATA_CARD.md").write_text(card, encoding="utf-8")
    write_json(root / "validation.json", summary)
    write_json(root / "manifest.json", {"version": VERSION, "validation": summary, "files": files(root)})
    return summary


def publish(root, run, summary):
    require(not RELEASE.exists(), "Published benchmark already exists")
    receipt = {**summary, "manifest_sha256": file_digest(root / "manifest.json"), "path": str(RELEASE)}
    _publish(root, RELEASE)
    write_json(run / "validation.json", receipt)
    write_json(RELEASE.with_suffix(".validation.json"), receipt)
    catalog = BENCHMARKS.parent / "catalog.json"
    with RunLock(BENCHMARKS.parent / ".catalog-lock"):
        state = read_json(catalog)
        entry = {"id": "bone_rrg_spine_mets_holdout_v1", "path": f"benchmarks/{VERSION}",
                 "producer": "finetune-data-lab", "purpose": "spine_bone_metastases_annotation_guided_rrg_evaluation_only",
                 "data_scope": "spine_mets_ct_only", "license": "CC-BY-4.0", "status": receipt["status"],
                 "access_policy": "immutable_published_version", "source_patient_groups": sum(receipt["splits"].values()),
                 "splits": receipt["splits"], "manifest_sha256": receipt["manifest_sha256"],
                 "validation_report": f"benchmarks/{VERSION}.validation.json"}
        require(not any(row["id"] == entry["id"] for row in state["assets"]), "Duplicate catalog asset")
        state["assets"].append(entry)
        write_json(catalog, state)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    require(1 <= args.workers <= 12, "Require a bounded number of verification workers")
    require(not RELEASE.exists(), "Published benchmark already exists")
    with RunLock(run / "build-lock"):
        plan = read_json(run / "selection.json")
        frozen = digest(plan)
        require(plan["version"] == VERSION, "Unexpected selection version")
        require(file_digest(PROBE / "contract.json") == plan["inputs"]["development_contract"]["sha256"],
                "Published development exclusion evidence has changed")
        root = run / "release-stage"
        for name in ("raw", "cases", "rejected"):
            (root / name).mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(args.workers) as pool:
            results = list(pool.map(lambda case: prepare(root, run, case, frozen), plan["cohort"]))
        print(dict(Counter(r["status"] if r else "waiting_for_source" for r in results)), flush=True)
        if args.publish:
            summary = finish(root, run, plan, results, args.workers)
            publish(root, run, summary)


if __name__ == "__main__":
    main()
