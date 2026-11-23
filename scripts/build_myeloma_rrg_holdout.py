"""Build and replay a patient-disjoint, annotation-guided myeloma CT holdout."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import tempfile

import nibabel as nib
import numpy as np
import pydicom
from pydicom.pixels import iter_pixels

from acquire_myeloma_rrg_holdout import CONTRACT, DOI, EXPANDED_CONTRACT, PARTITIONS, SOURCE_URL, file_digest, require
from finetune_data_lab.spine_geometry import CT_STORAGE, SEG_STORAGE, NATIVE_LE
from finetune_data_lab.storage import RunLock, read_json, write_json

POSITION_ATOL_MM = 0.001
DIRECTION_ATOL = 1e-5
PIXEL_SPACING_ATOL_MM = 1e-6
QUESTION = "Write concise Findings and Impression for the osteolytic spinal lesion distribution on this CT volume."
BASIS = "annotation_guided_osteolytic_spine_lesion_report"
PURPOSE = "myeloma_only_evaluation"


def close(a, b, atol):
    return bool(np.allclose(a, b, rtol=0, atol=atol))


def vec(value, size):
    result = np.asarray(value, dtype=np.float64)
    require(result.shape == (size,) and np.isfinite(result).all(), "Invalid spatial coordinates")
    return result


def single(ds, keyword):
    items = getattr(ds, keyword, ())
    require(len(items) == 1, f"Require exactly one DICOM {keyword}")
    return items[0]


def identity(ds, case, kind, sop_class):
    modality = "CT" if kind == "ct" else "SEG"
    require(str(ds.SOPClassUID) == str(ds.file_meta.MediaStorageSOPClassUID) == sop_class
            and ds.Modality == modality and str(ds.file_meta.TransferSyntaxUID) in NATIVE_LE
            and str(ds.SOPInstanceUID) == str(ds.file_meta.MediaStorageSOPInstanceUID),
            f"Unsupported {modality} DICOM object or transfer syntax")
    require(str(ds.PatientID) == case["patient"] and str(ds.StudyInstanceUID) == case["study_uid"]
            and str(ds.SeriesInstanceUID) == case[kind]["series_uid"] and ds.FrameOfReferenceUID,
            f"{modality} object differs from frozen patient, study or series")


def bound_file(folder, pin):
    name = pin["name"]
    require(re.fullmatch(r"[a-zA-Z0-9.-]+\.dcm", name), "Invalid source object name")
    path = folder / name
    require(path.is_file() and not path.is_symlink() and path.stat().st_size == pin["bytes"]
            and file_digest(path) == pin["sha256"], "Source DICOM file differs from acquisition receipt")
    return path


def load_ct(folder, case, pins):
    require(len(pins) == case["ct"]["instance_count"] and len({p["name"] for p in pins}) == len(pins),
            "Incomplete or duplicate CT object inventory")
    slices = []
    for pin in pins:
        path = bound_file(folder, pin)
        ds = pydicom.dcmread(path, stop_before_pixels=True)
        identity(ds, case, "ct", CT_STORAGE)
        require(getattr(ds, "NumberOfFrames", 1) == 1 and ds.SamplesPerPixel == 1 and ds.BitsAllocated == 16
                and (ds.Rows, ds.Columns) == (512, 512), "Unexpected CT image format")
        position = vec(ds.ImagePositionPatient, 3)
        slices.append((position, str(ds.SOPInstanceUID), path, ds))
    first = slices[0][3]
    direction = vec(first.ImageOrientationPatient, 6)
    u, v = direction.reshape(2, 3)
    require(close([u@u, v@v, u@v], [1, 1, 0], DIRECTION_ATOL), "Invalid CT orientation")
    normal = np.cross(u, v)
    require(close(normal, [0, 0, 1], DIRECTION_ATOL), "Expected native axial superior-increasing CT grid")
    spacing = vec(first.PixelSpacing, 2)
    require((spacing > 0).all(), "Invalid CT pixel spacing")
    slices.sort(key=lambda row: np.dot(row[0], normal))
    positions = np.array([row[0] for row in slices])
    z = positions @ normal
    step = float((z[-1] - z[0]) / (len(z) - 1))
    require(step > 0 and close(np.diff(z), step, POSITION_ATOL_MM)
            and close(positions, positions[0] + np.arange(len(z))[:,None]*step*normal, POSITION_ATOL_MM),
            "CT positions are irregular or drift in plane")
    frame = str(first.FrameOfReferenceUID)
    ct_uids = {uid: i for i, (_, uid, _, _) in enumerate(slices)}
    require(len(ct_uids) == len(slices), "Repeated CT SOP Instance UID")
    cal = float(first.RescaleSlope), float(first.RescaleIntercept)
    require(np.isfinite(cal).all() and cal[0] > 0 and first.RescaleType == "HU", "Unsupported CT intensity calibration")
    dt = np.int16 if first.PixelRepresentation else np.uint16
    pixels = np.empty((len(z), 512, 512), dtype=dt)
    pixel_hash = hashlib.sha256()
    for index, (_, _, path, ds) in enumerate(slices):
        require(str(ds.FrameOfReferenceUID) == frame and close(ds.ImageOrientationPatient, direction, DIRECTION_ATOL)
                and close(ds.PixelSpacing, spacing, PIXEL_SPACING_ATOL_MM)
                and (float(ds.RescaleSlope), float(ds.RescaleIntercept)) == cal and ds.RescaleType == "HU"
                and ds.PixelRepresentation == first.PixelRepresentation, "CT grid or calibration changes between slices")
        plane = pydicom.pixels.pixel_array(path)
        require(plane.shape == (512, 512) and plane.dtype == dt, "Invalid decoded CT pixels")
        pixels[index] = plane
        pixel_hash.update(plane.astype(plane.dtype.newbyteorder("<"), copy=False).tobytes())
    lps = np.eye(4)
    lps[:3, :3] = np.column_stack((u*spacing[1], v*spacing[0], normal*step))
    lps[:3, 3] = positions[0]
    grid = {"shape_zyx": list(pixels.shape), "spacing_xyz_mm": [float(spacing[1]), float(spacing[0]), step],
            "affine_lps_xyz": lps.tolist(), "frame_uid": frame, "stored_slope": cal[0], "stored_intercept": cal[1],
            "stored_pixels_sha256": pixel_hash.hexdigest(), "slice_spacing_source": "ImagePositionPatient"}
    return pixels, grid, positions, direction, spacing, ct_uids


def lesion_masks(path, case, known, geometry):
    _, grid, positions, direction, spacing, ct_uids = geometry
    seg = pydicom.dcmread(path, stop_before_pixels=True)
    identity(seg, case, "seg", SEG_STORAGE)
    require(str(seg.FrameOfReferenceUID) == grid["frame_uid"] and str(seg.SegmentationType) == "BINARY" and
            (seg.Rows, seg.Columns, seg.BitsAllocated, seg.BitsStored, seg.HighBit, seg.PixelRepresentation)
            == (512, 512, 1, 1, 0, 0), "SEG geometry, frame of reference, or encoding differs")
    global_ref = single(seg, "ReferencedSeriesSequence")
    ref_uid = str(global_ref.SeriesInstanceUID)
    require(re.fullmatch(r"[0-9]+(?:\.[0-9]+)*", ref_uid), "Invalid SEG source series UID")
    pinned_ref = case["index_seg_reference_uid"]
    require(pinned_ref is None or pinned_ref == ref_uid, "SEG source series differs from IDC reference index")
    require(ref_uid not in known or known[ref_uid] == case["study_uid"], "SEG refers to another study")
    direct = ref_uid == case["ct"]["series_uid"]
    require(direct or case["ct"]["series_description"] == "MonoE 40keV[HU]",
            "Indirect grid pairing requires the author's 40 keV reconstruction")
    references = [str(x.ReferencedSOPInstanceUID) for x in global_ref.ReferencedInstanceSequence
                  if str(x.ReferencedSOPClassUID) == CT_STORAGE]
    require(len(references) == len(global_ref.ReferencedInstanceSequence) == len(set(references)) > 0,
            "Inconsistent SEG reference inventory")
    reference_set = set(references)
    require(reference_set <= ct_uids.keys() if direct else reference_set.isdisjoint(ct_uids),
            "SEG series reference and CT SOP relationships contradict")
    shared = single(seg, "SharedFunctionalGroupsSequence")
    shared_direction = single(shared, "PlaneOrientationSequence").ImageOrientationPatient
    measures = single(shared, "PixelMeasuresSequence")
    require(close(shared_direction, direction, DIRECTION_ATOL)
            and close(measures.PixelSpacing, spacing, PIXEL_SPACING_ATOL_MM), "SEG orientation or pixel spacing mismatch")
    frames = seg.PerFrameFunctionalGroupsSequence
    require(0 < len(frames) == int(seg.NumberOfFrames) <= 5000, "SEG frame inventory differs")
    declared = {}
    for item in seg.SegmentSequence:
        number = int(item.SegmentNumber)
        require(number not in declared and re.fullmatch(r"Lesion_\d+", str(item.SegmentLabel)) and
                single(item, "SegmentedPropertyTypeCodeSequence").CodeMeaning == "Neoplasm",
                "SEG contains an unknown or non-lesion segment")
        declared[number] = {"source_segment_number": number, "source_segment_label": str(item.SegmentLabel),
                            "source_algorithm_type": str(item.SegmentAlgorithmType),
                            "voxels": 0, "axial_slices": 0, "bbox_xyz_min_max_exclusive": None}
    require(declared, "SEG has no declared lesions")
    occupied = {}
    known_frames, position_to_source = {}, {}
    seen = set()
    residual = 0.0
    for fg, plane in zip(frames, iter_pixels(path), strict=True):
        if hasattr(fg, "PlaneOrientationSequence"):
            require(close(single(fg, "PlaneOrientationSequence").ImageOrientationPatient, direction, DIRECTION_ATOL),
                    "Per-frame SEG orientation contradicts CT")
        if hasattr(fg, "PixelMeasuresSequence"):
            require(close(single(fg, "PixelMeasuresSequence").PixelSpacing, spacing, PIXEL_SPACING_ATOL_MM),
                    "Per-frame SEG spacing contradicts CT")
        number = int(single(fg, "SegmentIdentificationSequence").ReferencedSegmentNumber)
        source = single(single(fg, "DerivationImageSequence"), "SourceImageSequence")
        sop = str(source.ReferencedSOPInstanceUID)
        require(number in declared and sop in reference_set and str(source.ReferencedSOPClassUID) == CT_STORAGE
                and str(getattr(source, "SpatialLocationsPreserved", "YES")) == "YES",
                "SEG frame refers to an unsupported source image or segment")
        point = vec(single(fg, "PlanePositionSequence").ImagePositionPatient, 3)
        z = int(np.argmin(np.abs(positions[:, 2] - point[2])))
        error = float(np.max(np.abs(positions[z] - point)))
        require(error <= POSITION_ATOL_MM and (not direct or ct_uids[sop] == z),
                "SEG source frame does not identify the same physical CT plane")
        require(known_frames.setdefault(sop, z) == z and position_to_source.setdefault(z, sop) == sop,
                "SEG source SOP and positions do not map one-to-one")
        require((number, z) not in seen and plane.shape == (512, 512) and int(plane.max()) <= 1,
                "Repeated segment plane or invalid binary mask")
        seen.add((number, z))
        residual = max(residual, error)
        y, x = np.nonzero(plane)
        if not len(x):
            continue
        details = declared[number]
        old = details["bbox_xyz_min_max_exclusive"]
        new = [int(x.min()), int(y.min()), z, int(x.max())+1, int(y.max())+1, z+1]
        details["bbox_xyz_min_max_exclusive"] = new if old is None else [
            *(min(a,b) for a,b in zip(old[:3],new[:3],strict=True)),
            *(max(a,b) for a,b in zip(old[3:],new[3:],strict=True)),
        ]
        details["voxels"] += len(x)
        details["axial_slices"] += 1
        if z not in occupied:
            occupied[z] = plane.astype(np.uint8, copy=True)
        else:
            occupied[z] |= plane
    require(occupied and all(item["voxels"] > 0 for item in declared.values()), "Empty source lesion masks")
    union = np.zeros(grid["shape_zyx"], dtype=np.uint8)
    for z, plane in occupied.items():
        union[z] = plane
    n_voxels = int(np.count_nonzero(union))
    evidence = {
        "source_storage": "DICOM SEG", "source_segmented_series_uid": ref_uid, "frame_count": len(frames),
        "reference_ct_frames": len(known_frames),
        "pairing": "direct_sop_and_lps" if direct else "same_patient_study_frame_of_reference_and_lps_grid",
        "max_seg_to_ct_plane_residual_mm": residual, "position_tolerance_mm": POSITION_ATOL_MM,
        "lesion_count": len(declared), "axial_slices_with_lesions": len(occupied),
        "observed_union_voxels": n_voxels, "overlap_assignments": sum(x["voxels"] for x in declared.values()) - n_voxels,
        "mask_plane_min": min(occupied), "mask_plane_max": max(occupied),
        "max_mask_area_slice_index": max(sorted(occupied), key=lambda z: np.count_nonzero(occupied[z])),
        "segments": [declared[number] for number in sorted(declared)],
    }
    return union, evidence


def nifti(array, grid, label=False):
    ras = np.diag([-1., -1., 1., 1.]) @ np.asarray(grid["affine_lps_xyz"])
    result = nib.Nifti1Image(array.transpose(2,1,0), ras)
    result.header.set_xyzt_units("mm")
    result.header.set_slope_inter(1.0 if label else grid["stored_slope"],
                                  0.0 if label else grid["stored_intercept"])
    return result


def check_volume(saved, expected):
    image = nib.load(saved)
    require(image.shape == expected.shape and image.get_data_dtype() == expected.get_data_dtype()
            and close(image.affine, expected.affine, POSITION_ATOL_MM)
            and image.header.get_xyzt_units()[0] == "mm", "Saved NIfTI grid differs from source replay")
    slope, intercept = expected.header.get_slope_inter()
    require(close([image.dataobj.slope,image.dataobj.inter], [slope,intercept], 1e-5)
            and np.array_equal(image.dataobj.get_unscaled(), expected.dataobj),
            "Saved NIfTI pixels or calibration differ from source replay")


def record(root, case, known, *, writing):
    exam = case["exam"]
    raw = root / "raw" / exam
    receipt = read_json(raw / "receipt.json")
    require(receipt["case"] == case and len(receipt["objects"]["seg"]) == 1, "Acquisition doesn't match frozen case")
    masks, = receipt["objects"]["seg"]
    original_mask = bound_file(raw / "seg", masks)
    ct = load_ct(raw / "ct", case, receipt["objects"]["ct"])
    pixels, grid, *_ = ct
    union, evidence = lesion_masks(original_mask, case, known, ct)
    root_volume = Path("volumes") / exam
    relative_ct, relative_mask = root_volume / "ct.nii.gz", root_volume / "lesion-mask.nii.gz"
    if writing:
        (root / root_volume).mkdir(parents=True)
    for name, array, is_mask in [(relative_ct, pixels, False), (relative_mask, union, True)]:
        image = nifti(array, grid, is_mask)
        if writing:
            nib.save(image, root / name)
        else:
            check_volume(root / name, image)
    n, slices = evidence["lesion_count"], evidence["axial_slices_with_lesions"]
    subject = "1 annotated osteolytic lesion is" if n == 1 else f"{n} annotated osteolytic lesions are"
    plane_word = "slice" if slices == 1 else "slices"
    findings = f"Within the imaged spine, {subject} present across {slices} axial {plane_word}."
    impression = "Multifocal osteolytic spinal lesions." if n > 1 else "Osteolytic spinal lesion."
    identity_data = {"source_id": f"Spinal-Multiple-Myeloma-SEG:{exam}",
                     "patient_id": f"Spinal-Multiple-Myeloma-SEG:{case['patient']}",
                     "exam_id": case["study_uid"], "split": case["split"]}
    answer = identity_data | {"images": [relative_ct.as_posix()], "modalities": ["CT"], "instruction": QUESTION,
                             "findings": findings, "impression": impression, "report_source": BASIS,
                             "report": f"Findings: {findings}\nImpression: {impression}"}
    label = identity_data | {"acquisition": grid | {"ct":relative_ct.as_posix(), "ct_series_uid":case["ct"]["series_uid"],
                  "reconstruction":case["ct"]["series_description"], "source_receipt": f"raw/{exam}/receipt.json"},
             "lesion_annotation": evidence | {"mask":relative_mask.as_posix(),
                                           "source_dicom_seg":original_mask.relative_to(root).as_posix()},
             "source_reference":{"disease":"multiple myeloma", "lesion_description":"osteolytic spinal lesions",
                                 "basis":"source_dataset_and_lesion_segmentation", "independent_medical_validation":None}}
    return answer, label


def validate_cohort(selection):
    contract = selection["contract"]
    require(contract in (CONTRACT, EXPANDED_CONTRACT), "Unknown myeloma cohort contract")
    cohort = selection["cohort"]
    assigned = selection["patient_splits"]
    expanded = contract == EXPANDED_CONTRACT
    count = 67 if expanded else 24
    patients = {r["patient"] for r in cohort}
    require(len(assigned) == selection["all_source_patients"] == 67 and len(cohort) == count and
            len(patients) == len({r["study_uid"] for r in cohort}) == len({r["exam"] for r in cohort}) == count,
            "Cohort identifiers are not unique")
    require(set(assigned.values()) == set(PARTITIONS) and all(
        row["split"] == assigned[row["patient"]] for row in cohort), "Candidate falls outside frozen patient assignment")
    if expanded:
        parent = selection["parent"]
        require(patients == assigned.keys() and parent["contract"] == CONTRACT and
                parent["inherited_exams"] == [row["exam"] for row in cohort[:24]],
                "Expanded cohort does not preserve the frozen patient census and parent order")
    else:
        require("parent" not in selection, "v1 cohort cannot inherit another release")


def render(root, selection, known, *, writing, inherited=None):
    rows, labels, quarantined = [], [], []
    validate_cohort(selection)
    cases = selection["cohort"]

    def replay(case):
        try:
            if inherited is not None and case["exam"] in inherited:
                row, label = inherited[case["exam"]]
            else:
                row, label = record(root, case, known, writing=writing)
            return row, label, None
        except (ValueError, OSError, AttributeError, TypeError) as error:
            return None, None, f"{type(error).__name__}: {error}"

    workers = 4 if selection["contract"] == EXPANDED_CONTRACT else 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = pool.map(replay, cases)
        for case, (row, label, error) in zip(cases, results, strict=True):
            if error:
                quarantined.append({"exam":case["exam"], "split":case["split"], "reason":error})
                print(f"QUARANTINED {case['exam']}: {error}", flush=True)
                continue
            rows.append(row)
            labels.append(label)
            if writing:
                print(f"BUILT {case['split']} {case['exam']}", flush=True)
    require(len({r["acquisition"]["stored_pixels_sha256"] for r in labels}) == len(labels),
            "Duplicate source CT pixels among accepted patients")
    payload = {"accepted.jsonl":rows, "labels.jsonl":labels, "quarantine.jsonl":quarantined}
    for part in (*PARTITIONS, "train"):
        payload[f"{part}.jsonl"] = [r for r in rows if r["split"] == part]
    summary = {"status":"complete" if len(rows)==len(selection["cohort"]) else "partial", "purpose":PURPOSE,
               "splits":{p:len(payload[f"{p}.jsonl"]) for p in (*PARTITIONS,"train")},
               "source_patients":len({r["patient_id"] for r in rows}), "complete_ct_lesion_mask_report_pairs":len(rows),
               "candidate_exams":len(selection["cohort"]), "quarantined_exams":len(quarantined),
               "pairing_modes":dict(Counter(r["lesion_annotation"]["pairing"] for r in labels)),
               "framework_3d_preprocessing_verified":False, "original_report":False, "training_started":False}
    return payload, summary


def jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False)+"\n" for r in rows)


def parent_records(parent, selection):
    lineage = selection["parent"]
    require(parent is not None and file_digest(parent/"manifest.json") == lineage["manifest_sha256"] and
            file_digest(parent/"selection.json") == lineage["selection_sha256"],
            "Expanded holdout requires the exact frozen v1 release")
    source = read_json(parent/"selection.json")
    require(source["contract"] == CONTRACT and source["patient_splits"] == selection["patient_splits"] and
            source["cohort"] == selection["cohort"][:24], "Expanded holdout changed the original patient assignments")
    manifest = read_json(parent/"manifest.json")
    rows = []
    for name in ("accepted.jsonl", "labels.jsonl"):
        path = parent/name
        require(file_digest(path) == manifest["artifacts"][name], "Parent report or structure digest differs")
        rows.append([json.loads(line) for line in path.read_text().splitlines()])
    require(len(rows[0]) == len(rows[1]) == 24, "Incorrect number of frozen v1 records")
    result = {}
    for case, row, label in zip(source["cohort"], *rows, strict=True):
        key = case["exam"]
        require(row["source_id"] == label["source_id"] == f"Spinal-Multiple-Myeloma-SEG:{key}"
                and row["split"] == label["split"] == case["split"], "Parent records are not in frozen order")
        result[key] = (row, label)
    return result, manifest["artifacts"]


def verify(root, *, parent=None):
    manifest = read_json(root / "manifest.json")
    paths = {f.relative_to(root).as_posix():f for f in root.rglob("*") if f.is_file()}
    selection = read_json(root / "selection.json")
    require(manifest["contract"] == selection["contract"] and manifest["purpose"] == PURPOSE and
            set(paths) == set(manifest["artifacts"]) | {"manifest.json"} and
            not any(f.is_symlink() for f in root.rglob("*")), "Release files differ from artifact inventory")
    require(all(file_digest(paths[name]) == sha for name, sha in manifest["artifacts"].items()),
            "Release artifact digest differs")
    if parent is not None:
        _, artifacts = parent_records(parent, selection)
        require(all(manifest["artifacts"].get(name) == sha for name, sha in artifacts.items()
                    if name.startswith(("raw/", "volumes/"))), "Expanded holdout changed a frozen v1 artifact")
        for name in ("accepted.jsonl", "labels.jsonl", "validation.jsonl", "test.jsonl"):
            require((root/name).read_bytes().startswith((parent/name).read_bytes()),
                    "Expanded holdout changed an original report, label or split row")
    source = read_json(root / "source-series-map.json")
    require(source["source_index_sha256"] == selection["source_index_sha256"], "Source mapping inventory differs")
    contents, summary = render(root, selection, source["study_by_series_uid"], writing=False)
    require(all((root/name).read_text() == jsonl(rows) for name, rows in contents.items())
            and summary == read_json(root/"summary.json") and summary["splits"] == manifest["counts"], "Replay differs from published outputs")
    return summary


def build(run, *, parent=None):
    out = run / "dataset"
    if out.exists():
        return verify(out, parent=parent)
    selection = read_json(run / "selection.json")
    validate_cohort(selection)
    inherited = {}
    if selection["contract"] == EXPANDED_CONTRACT:
        inherited, _ = parent_records(parent, selection)
    require((parent is not None) == bool(inherited), "Parent path does not match release version")
    source = read_json(run / "source-series-map.json")
    require(source["source_index_sha256"] == selection["source_index_sha256"], "Source mapping inventory differs")
    with tempfile.TemporaryDirectory(dir=run) as temp:
        root = Path(temp)/"dataset"
        root.mkdir(mode=0o700)
        for filename in ("selection.json","source-series-map.json"):
            shutil.copyfile(run/filename, root/filename)
        for case in selection["cohort"]:
            exam = case["exam"]
            base = parent if exam in inherited else run
            src = base/"raw"/exam
            if (src/"receipt.json").is_file():
                shutil.copytree(src, root/"raw"/exam, ignore=shutil.ignore_patterns("*.part"))
            if exam in inherited:
                shutil.copytree(parent/"volumes"/exam, root/"volumes"/exam)
        contents, summary = render(root, selection, source["study_by_series_uid"], writing=True, inherited=inherited)
        for name, rows in contents.items():
            (root/name).write_text(jsonl(rows), encoding="utf-8")
        selection_note = (
            "扩展版继承首版 24 位患者的记录与体文件，沿用全部 67 位患者的冻结划分。"
            "其余患者按既定规则各选一次检查。"
            if inherited else "首批按传输体积选择，每个分区目标 12 位患者。"
        )
        (root/"DATA_CARD.md").write_text(f"""# 脊柱多发性骨髓瘤 RRG 评估集

本包单独评估骨髓瘤相关脊柱溶骨性病灶。验证集 {summary['splits']['validation']} 次检查，测试集 {summary['splits']['test']} 次检查，训练集为空。
以 IDC 的来源患者标识冻结划分，每位入选患者取一次检查。{selection_note}
每条记录指向完整发布 CT 体数据，监督文本是依据来源病灶 SEG 合成的英文 Findings 与 Impression。结构化记录保留原 SEG 病灶编号、逐病灶区域、联合掩码及配对记录。

引用可解析时逐帧核对来源 CT SOP。源引用在发布 CT 中不可解析时，采用作者用于病灶标注的 40 keV 重建，核验同患者、同检查、同参考坐标系和逐帧 LPS 网格，禁止插值。
原始 CT 和 SEG 保留于包内。报告覆盖本次影像的标注病灶。临床原始报告、未标注病灶、分期和疗效不在该监督范围。三维训练框架预处理待验收。

来源 Nohel et al.，Spinal-Multiple-Myeloma-SEG，版本 1，CC BY 4.0。源标注经派生用于报告与联合掩码。
[TCIA 来源]({SOURCE_URL}) · [数据 DOI](https://doi.org/{DOI}) · [IDC 下载入口](https://portal.imaging.datacommons.cancer.gov/collections/spinal_multiple_myeloma_seg/)
""", encoding="utf-8")
        write_json(root/"summary.json", summary)
        write_json(root/"manifest.json", {"contract":selection["contract"],"purpose":PURPOSE,"counts":summary["splits"],
            "artifacts":{f.relative_to(root).as_posix():file_digest(f) for f in root.rglob("*") if f.is_file()}})
        root.rename(out)
    return summary


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--run", type=Path, required=True)
    args.add_argument("--verify", action="store_true")
    args.add_argument("--parent", type=Path, help="Immutable v1 release for v2 build and inheritance verification")
    parsed = args.parse_args()
    if parsed.verify:
        result = verify(parsed.run, parent=parsed.parent)
    else:
        with RunLock(parsed.run):
            result = build(parsed.run, parent=parsed.parent)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
