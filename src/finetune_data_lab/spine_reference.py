"""Lossless, non-DICOM CT-grid references for one pinned development asset.

Original SEG dimension indices remain evidence, including their contradictions.
This module creates a separate engineering reference, never a repaired DICOM,
tumour boundary, negative label, medical truth or training dataset.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import zipfile

import numpy as np

from . import spine_geometry as geometry

VERSION = "spine-ct-derived-reference-1"
SOURCE_MANIFEST_SHA256 = "20ef1d58cf7e8d20cbfa112357dd02212fd1cdd653ece71a8643067e4a7de5b8"
MAX_MASK_VOXELS = 512_000_000


class ReferenceError(ValueError):
    """A source pin, geometry check or derived reference is inconsistent."""


def _require(condition, message):
    if not condition:
        raise ReferenceError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def _json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, "Duplicate JSON key")
            result[key] = value
        return result
    try:
        return json.loads(path.read_bytes(), object_pairs_hook=pairs,
                          parse_constant=lambda _: (_ for _ in ()).throw(ReferenceError("Nonfinite JSON")))
    except (ValueError, UnicodeError) as exc:
        raise ReferenceError("Invalid JSON artifact: "+path.name) from exc


def contract():
    return {"version": VERSION, "implementation_sha256": _sha(Path(__file__).read_bytes()),
            "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
            "diagnosis_contract": geometry.diagnosis_contract(),
            "format": "Non-DICOM deterministic ZIP/NPY; masks packed little-bit-order per original SEG frame",
            "canonical_position": "source CT physical slice index + 1, globally within the complete CT series",
            "canonical_segment": "one-based ordinal of sorted original SegmentNumber values",
            "canonical_frame": "zero-based order of (source CT physical slice index, original segment number)",
            "source_indices_repaired": False, "interpolation": False,
            "purpose": "evaluation_only", "production_eligible": False,
            "clinical_truth_verified": False, "max_mask_voxels": MAX_MASK_VOXELS}


def _safe(name):
    _require(isinstance(name, str) and name and "\\" not in name,
             "Invalid portable artifact path")
    path = PurePosixPath(name)
    _require(not path.is_absolute() and path.as_posix() == name
             and all(part not in (".", "..") for part in path.parts), "Unsafe artifact path")
    return name


def _inventory(root):
    _require(root.is_dir() and not root.is_symlink(), "Asset must be a nonsymlink directory")
    result = {}
    for path in sorted(root.rglob("*")):
        _require(not path.is_symlink(), "Symlink inside immutable asset")
        if path.is_dir():
            continue
        _require(path.is_file(), "Unsupported asset member")
        before = path.stat()
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while block := stream.read(1024*1024):
                digest.update(block)
        after = path.stat()
        _require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),
                 "Asset changed while reading")
        result[path.relative_to(root).as_posix()] = {"bytes": after.st_size, "sha256": digest.hexdigest()}
    return result


def _check_inventory(root, manifest):
    files = manifest.get("files")
    _require(isinstance(files, dict) and files and "manifest.json" not in files,
             "Missing exact asset file inventory")
    for name, pin in files.items():
        _safe(name)
        _require(isinstance(pin, dict) and set(pin)=={"bytes", "sha256"}
                 and type(pin["bytes"]) is int and pin["bytes"]>=0
                 and isinstance(pin["sha256"], str) and re.fullmatch("[0-9a-f]{64}",pin["sha256"]),
                 "Invalid artifact pin")
    actual = _inventory(root)
    _require(set(actual)==set(files)|{"manifest.json"}, "Asset file inventory differs (missing/additional files)")
    _require(all(actual[name]==pin for name,pin in files.items()), "Asset bytes differ from manifest")
    return actual


def _source(source):
    source = Path(source).absolute()
    _require(not any(p.is_symlink() for p in (source,*source.parents)), "Source path contains a symlink")
    _require(_sha((source/"manifest.json").read_bytes())==SOURCE_MANIFEST_SHA256,
             "Unsupported or changed pinned source manifest")
    manifest = _json(source/"manifest.json")
    _require(manifest.get("version")=="spine-mets-original-probe-1"
             and manifest.get("purpose")=="evaluation_only" and manifest.get("status")=="quarantined",
             "Unsupported source purpose/version/status")
    inventory = _check_inventory(source,manifest)
    provenance = _json(source/"provenance.json")
    reservations = provenance.get("patient_reservations",[])
    patient_ids = [row.get("patient_id") for row in reservations]
    _require(patient_ids and len(patient_ids)==len(set(patient_ids))
             and all(isinstance(p,str) and re.fullmatch(r"[A-Za-z0-9_-]+",p) for p in patient_ids),
             "Invalid source patient identities")
    _require(manifest.get("source_patients")==len(patient_ids), "Source patient count differs")
    for row in reservations:
        _require(row.get("allowed_for_production_training") is False
                 and row.get("all_patient_studies_views_series_and_derivatives_inherit_group") is True,
                 "Source patient reservation is not evaluation-only")
    return source, inventory, provenance, sorted(patient_ids)


def _packed_bytes(array):
    _require(not np.ma.isMaskedArray(array) and isinstance(array,np.ndarray)
             and array.dtype == np.dtype("uint8") and array.ndim==2,
             "Packed masks must be an unmasked two-dimensional uint8 array")
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer,np.ascontiguousarray(array),allow_pickle=False)
    output = io.BytesIO()
    with zipfile.ZipFile(output,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        info = zipfile.ZipInfo("packed.npy",date_time=(1980,1,1,0,0,0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.create_system = 3
        info.external_attr = 0o100644 << 16
        archive.writestr(info,buffer.getvalue(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    return output.getvalue()


def _unpack(raw,shape):
    _require(isinstance(shape,list) and len(shape)==3 and all(type(v) is int and v>0 for v in shape)
             and shape[0]*shape[1]*shape[2]<=MAX_MASK_VOXELS, "Invalid/bounded mask shape")
    frames,rows,cols = shape
    width = (rows*cols+7)//8
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            entries = archive.infolist()
            _require(len(entries)==1 and entries[0].filename=="packed.npy"
                     and not entries[0].flag_bits & 1
                     and entries[0].file_size<=frames*width+1024, "Unexpected/bounded packed archive")
            payload = archive.read(entries[0])
        stream = io.BytesIO(payload)
        # Reject forged NPY dimensions before numpy can allocate their shape.
        _require(np.lib.format.read_magic(stream)==(1,0), "Unsupported packed NPY version")
        declared_shape,fortran,dtype = np.lib.format.read_array_header_1_0(stream,max_header_size=1024)
        _require(declared_shape==(frames,width) and fortran is False and dtype==np.dtype("uint8")
                 and len(payload)-stream.tell()==frames*width, "Packed NPY header/byte extent differs")
        stream.seek(0)
        array = np.load(stream,allow_pickle=False)
        _require(stream.tell()==len(payload), "Trailing packed array payload")
        _require(not np.ma.isMaskedArray(array) and array.dtype==np.dtype("uint8")
                 and array.shape==(frames,width), "Packed mask dtype/shape differs")
        bits = np.unpackbits(array,axis=1,bitorder="little")
        _require(not bool(bits[:,rows*cols:].any()), "Nonzero packed mask padding")
        return bits[:,:rows*cols].reshape(frames,rows,cols)
    except ReferenceError:
        raise
    except (ValueError,KeyError,OSError,EOFError,zipfile.BadZipFile) as exc:
        raise ReferenceError("Invalid packed mask artifact") from exc


def _remap(mask,mapping,rows,cols):
    _require(not np.ma.isMaskedArray(mask) and mask.dtype==np.dtype("uint8")
             and mask.ndim==2 and bool(np.isin(mask,[0,1]).all()), "Invalid raw binary mask")
    matrix = np.asarray(mapping["seg_column_row_to_ct_column_row"])
    _require(matrix.shape==(2,2) and matrix.dtype.kind in "iu"
             and bool(np.isin(matrix,[-1,0,1]).all())
             and bool((np.abs(matrix).sum(axis=0)==1).all())
             and bool((np.abs(matrix).sum(axis=1)==1).all()), "Invalid recorded signed permutation")
    expected_offset = np.where(matrix.sum(axis=1)<0,[cols-1,rows-1],0)
    _require(mapping["ct_column_row_offset"]==expected_offset.tolist()
             and mapping["interpolation"] is False and mapping["full_grid_bijection"] is True,
             "Recorded grid mapping is not a complete integer bijection")
    axes = np.argmax(np.abs(matrix),axis=1)
    result = mask.transpose((1-int(axes[1]),1-int(axes[0])))
    if matrix[1,axes[1]]<0:
        result = result[::-1,:]
    if matrix[0,axes[0]]<0:
        result = result[:,::-1]
    result = np.ascontiguousarray(result,dtype=np.uint8)
    _require(result.shape==(rows,cols) and np.count_nonzero(result)==np.count_nonzero(mask),
             "Reindexing changed the complete grid/cardinality")
    return result


def _one_record(provenance,key,patient):
    records = [r for r in provenance.get(key,[]) if r.get("patient_id")==patient]
    _require(len(records)==1, "Missing/duplicate source metadata record")
    return records[0]


def _patient(source,provenance,patient):
    original = _json(source/f"geometry/{patient}/audit.json")
    _require(original.get("input_manifest",{}).get("contract")==geometry.diagnosis_contract(),
             "Frozen source diagnosis implementation/policy differs")
    ct = source/f"originals/{patient}/CT"
    seg_paths = sorted((source/f"originals/{patient}/SEG").glob("*.dcm"))
    _require(len(seg_paths)==1, "Require exactly one original SEG")
    report = geometry.diagnose_patient(ct,seg_paths[0],original["expected"])
    _require(report==original and report["source"]["patient_id"]==patient,
             "Current diagnosis differs from frozen source geometry/identity")
    import pydicom
    seg = pydicom.dcmread(seg_paths[0])
    masks = seg.pixel_array
    if masks.ndim==2:
        masks = masks[np.newaxis,...]
    _require(masks.dtype==np.dtype("uint8") and masks.shape==(report["seg"]["frame_count"],report["seg"]["rows"],report["seg"]["columns"]),
             "Source decoded masks differ")
    rows,cols = report["ct"]["rows"],report["ct"]["columns"]
    packed = np.zeros((len(masks),(rows*cols+7)//8),dtype=np.uint8)
    segments = sorted(row["segment_number"] for row in report["segments"])
    ordinals = {number:index+1 for index,number in enumerate(segments)}
    canonical = sorted(report["seg"]["frames"],key=lambda r:(r["source_ct_slice_index"],r["segment_number"]))
    canonical_indices = {row["frame_index"]:index for index,row in enumerate(canonical)}
    frames = []
    for index,(mask,row) in enumerate(zip(masks,report["seg"]["frames"],strict=True)):
        _require(row["frame_index"]==index, "Source frame inventory differs")
        mapped = _remap(mask,row["grid_mapping"],rows,cols)
        _require(_sha(f"seg-binary-u8-1\0{mask.shape[1]}\0{mask.shape[0]}\0".encode()+mask.tobytes())==row["binary_pixels_sha256"]
                 and _sha(f"seg-mapped-ct-binary-u8-1\0{cols}\0{rows}\0".encode()+mapped.tobytes())==row["mapped_ct_binary_pixels_sha256"]
                 and int(mapped.sum())==row["segmented_pixels"], "Raw/mapped mask hashes or voxel counts differ from diagnosis")
        packed[index] = np.packbits(mapped.reshape(-1),bitorder="little")
        nonempty = bool(mapped.any())
        frames.append({**row,"canonical_frame_index":canonical_indices[index],
                       "canonical_dimension_index_values":[ordinals[row["segment_number"]],row["source_ct_slice_index"]+1],
                       "reference_boundary_flags":{"row_min":bool(mapped[0,:].any()),
                           "row_max":bool(mapped[-1,:].any()),"column_min":bool(mapped[:,0].any()),
                           "column_max":bool(mapped[:,-1].any()),
                           "ct_volume_first_slice":nonempty and row["source_ct_slice_index"]==0,
                           "ct_volume_last_slice":nonempty and row["source_ct_slice_index"]==report["ct"]["instance_count"]-1}})
    anatomy = _one_record(provenance,"anatomical_segmentation_source_records",patient)
    _require([(r["segment_number"],r["literal_segment_label"]) for r in anatomy["segments"]]
             ==[(r["segment_number"],r["label"]) for r in report["segments"]], "Source anatomy labels differ")
    data = _packed_bytes(packed)
    segment_records = []
    for segment in report["segments"]:
        observed = [f for f in frames if f["segment_number"]==segment["segment_number"]]
        nonempty = [f["source_ct_slice_index"] for f in observed if f["segmented_pixels"]>0]
        segment_records.append({**segment,"reference_coverage":{
            "unrepresented_ct_slice_count":report["ct"]["instance_count"]-len(observed),
            "unrepresented_pairs_semantics":"not_annotated_no_absence_inference",
            "nonempty_ct_slice_index_min":min(nonempty) if nonempty else None,
            "nonempty_ct_slice_index_max":max(nonempty) if nonempty else None,
            "mask_touches_volume_boundary":any(any(f["reference_boundary_flags"].values()) for f in observed),
            "anatomical_structure_complete_in_acquired_volume_verified":False}})
    metadata = {"version":VERSION,"patient_id":patient,"purpose":"evaluation_only",
        "status":"engineering_reference_only","production_eligible":False,"clinical_truth_verified":False,
        "source_SEG_status":report["status"],"source_indices_repaired":False,"dicom_conformance_certified":False,
        "source_diagnosis":f"geometry/{patient}/audit.json","source_identity":report["source"],
        "source_dimension_index_issues":report["dimension_index_issues"],
        "source_dimension_indices_consistent":report["dimension_indices_consistent"],
        "ct":report["ct"],"original_SEG_frame_count":len(masks),"segments":segment_records,"frames":frames,
        "mask_storage":{"path":"masks.npz","array":"packed","dtype":"uint8","bitorder":"little",
                        "unpacked_shape":[len(masks),rows,cols],"packed_shape":list(packed.shape),
                        "frame_order":"original SEG frame_index, never dimension ordinal order",
                        "packed_bytes_sha256":_sha(packed.tobytes()),"sha256":_sha(data),"bytes":len(data)},
        "anatomical_source_record":anatomy,
        "clinical_source_record":_one_record(provenance,"clinical_source_records",patient),
        "patient_reservation":_one_record(provenance,"patient_reservations",patient),
        "semantics":{"whole_vertebra_masks_are_tumor_masks":False,"empty_masks_prove_absence":False,
                     "unrepresented_CT_segment_pairs":"not_annotated_no_absence_inference",
                     "new_lesion_or_negative_labels":0,"new_training_rows":0,"model_calls":0,"training_started":False}}
    return metadata,data


def _materialize(source):
    source,inventory,provenance,patients = _source(source)
    artifacts = {}
    counts = []
    for patient in patients:
        metadata,data = _patient(source,provenance,patient)
        artifacts[f"patients/{patient}/reference.json"] = _encoded(metadata)
        artifacts[f"patients/{patient}/masks.npz"] = data
        counts.append({"patient_id":patient,"frames":metadata["original_SEG_frame_count"],
                       "segmented_voxels":sum(r["segmented_pixels"] for r in metadata["frames"]),
                       "ct_instances":metadata["ct"]["instance_count"]})
    report = {"version":VERSION,"status":"engineering_reference_only","purpose":"evaluation_only",
        "contract":contract(),"source":{"version":"spine-mets-original-probe-1","manifest_path":"manifest.json",
            "manifest_sha256":SOURCE_MANIFEST_SHA256,"files":inventory},
        "patients":counts,"all_original_SEG_frames_preserved":True,"originals_unchanged":True,
        "source_indices_repaired":False,"original_SEG_quarantine_preserved":True,
        "production_eligible":False,"clinical_truth_verified":False,"dicom_conformance_certified":False,
        "sft_rows_created":0,"new_medical_labels":0,"model_calls":0,"training_started":False}
    artifacts["reference.json"] = _encoded(report)
    # Re-read all source bytes after decode/remap so concurrent mutations fail.
    _require(_inventory(source)==inventory, "Source changed during derived reference construction")
    return report,artifacts


def build_reference(source: Path, output: Path) -> dict:
    """Build into a new directory, without altering source DICOM or quarantine."""
    source,output = Path(source).absolute(),Path(output).absolute()
    _require(not output.exists() and not any(p.is_symlink() for p in (output,*output.parents)),
             "Reference output must be a new nonsymlink directory")
    _require(not output.is_relative_to(source) and not source.is_relative_to(output),
             "Reference output overlaps immutable source")
    report,artifacts = _materialize(source)
    output.parent.mkdir(parents=True,exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".spine-reference-",dir=output.parent))
    try:
        for name,raw in artifacts.items():
            path = stage/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(raw)
        manifest = {"version":VERSION,"purpose":"evaluation_only","contract":contract(),
                    "files":{name:{"bytes":len(raw),"sha256":_sha(raw)} for name,raw in sorted(artifacts.items())}}
        (stage/"manifest.json").write_bytes(_encoded(manifest))
        from .fracatlas_benchmark import _publish
        _publish(stage,output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return report


def verify_reference(source: Path, reference: Path) -> dict:
    """Read-only replay of pins, diagnosis, exact masks, canonical indices and bytes."""
    reference = Path(reference).absolute()
    _require(not any(p.is_symlink() for p in (reference,*reference.parents)), "Reference path contains a symlink")
    manifest = _json(reference/"manifest.json")
    _require(manifest.get("version")==VERSION and manifest.get("purpose")=="evaluation_only"
             and manifest.get("contract")==contract(), "Derived reference code/policy changed")
    before = _check_inventory(reference,manifest)
    report,expected = _materialize(source)
    _require(set(expected)==set(manifest["files"]), "Derived reference artifact coverage differs")
    for name,raw in expected.items():
        actual = (reference/name).read_bytes()
        _require(actual==raw, "Derived reference replay differs: "+name)
        if name.endswith("masks.npz"):
            metadata = _json(reference/str(Path(name).parent/"reference.json"))
            masks = _unpack(actual,metadata["mask_storage"]["unpacked_shape"])
            for index,row in enumerate(metadata["frames"]):
                mask = masks[index]
                _require(int(mask.sum())==row["segmented_pixels"], "Derived voxel count differs")
    _require(_inventory(reference)==before, "Derived reference changed during verification")
    return {"version":VERSION,"status":"passed","verification_scope":"exact source-relative engineering replay",
            "source_manifest_sha256":SOURCE_MANIFEST_SHA256,"patients":report["patients"],
            "all_frames_preserved":True,"source_unchanged":True,"reference_unchanged":True,
            "production_eligible":False,"clinical_truth_verified":False,
            "original_SEG_quarantine_preserved":True,"model_calls":0,"training_started":False}


def load_patient_masks(reference: Path, patient_id: str) -> np.ndarray:
    """Read exact CT-grid uint8 masks in original SEG frame order.

    This checks local artifact integrity, binary packing and per-frame hashes.
    Call ``verify_reference(source, reference)`` first to authenticate the parent
    source and replay geometry; this loader alone cannot authenticate a source.
    """
    _require(isinstance(patient_id,str) and re.fullmatch(r"[A-Za-z0-9_-]+",patient_id),
             "Unsafe patient identity")
    reference = Path(reference).absolute()
    _require(not any(p.is_symlink() for p in (reference,*reference.parents)), "Reference path contains a symlink")
    manifest = _json(reference/"manifest.json")
    _require(manifest.get("version")==VERSION and manifest.get("purpose")=="evaluation_only"
             and manifest.get("contract")==contract(), "Derived reference code/policy changed")
    _check_inventory(reference,manifest)
    metadata = _json(reference/f"patients/{patient_id}/reference.json")
    _require(metadata.get("patient_id")==patient_id and metadata.get("version")==VERSION
             and metadata.get("production_eligible") is False, "Patient reference identity/purpose differs")
    storage = metadata["mask_storage"]
    raw = (reference/f"patients/{patient_id}/masks.npz").read_bytes()
    _require(storage["path"]=="masks.npz" and storage["array"]=="packed" and storage["dtype"]=="uint8"
             and storage["bitorder"]=="little" and storage["sha256"]==_sha(raw) and storage["bytes"]==len(raw),
             "Patient mask storage differs")
    masks = _unpack(raw,storage["unpacked_shape"])
    _require(len(metadata["frames"])==len(masks)==metadata["original_SEG_frame_count"], "Patient frame count differs")
    for index,row in enumerate(metadata["frames"]):
        mask = masks[index]
        _require(row["frame_index"]==index and int(mask.sum())==row["segmented_pixels"]
                 and _sha(f"seg-mapped-ct-binary-u8-1\0{mask.shape[1]}\0{mask.shape[0]}\0".encode()+mask.tobytes())
                     ==row["mapped_ct_binary_pixels_sha256"], "Patient mask hash/count differs")
    return masks
