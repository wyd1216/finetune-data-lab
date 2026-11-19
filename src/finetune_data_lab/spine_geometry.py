"""Strict source-relative audit for native single-frame CT and binary DICOM SEG.

This is a small geometry reader, not a general DICOM converter or a clinical
label verifier. No images, masks, training records, or negative labels are made.
The optional pydicom dependency is imported only when an audit is requested.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

VERSION = "spine-ct-binary-seg-geometry-2"
DIAGNOSIS_VERSION = "spine-ct-binary-seg-diagnosis-1"
CT_STORAGE = "1.2.840.10008.5.1.4.1.1.2"
SEG_STORAGE = "1.2.840.10008.5.1.4.1.1.66.4"
NATIVE_LE = {"1.2.840.10008.1.2", "1.2.840.10008.1.2.1"}
ORIENTATION_ATOL = 1e-5
POSITION_ATOL_MM = 1e-3
SPACING_ATOL_MM = 1e-6
GRID_INDEX_ATOL = 1e-4
REQUIRED = {"patient_id", "study_uid", "ct_series_uid", "seg_series_uid", "ct_instance_count"}


class GeometryAuditError(ValueError):
    """Evidence is unsupported, incomplete, or geometrically inconsistent."""


def _require(condition, reason):
    if not condition:
        raise GeometryAuditError(reason)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def contract():
    return {"version": VERSION, "implementation_sha256": _sha(Path(__file__).read_bytes()),
        "transfer_syntax": sorted(NATIVE_LE), "segmentation_type": "BINARY",
        "orientation_atol": ORIENTATION_ATOL, "position_atol_mm": POSITION_ATOL_MM,
        "pixel_spacing_atol_mm": SPACING_ATOL_MM,
        "grid_index_atol_pixels": GRID_INDEX_ATOL,
        "seg_to_ct_grid": "Full-grid signed permutation plus integer offset only; no interpolation, scaling, shear, crop or subpixel translation",
        "dimension_indices":"Global nominal ReferencedSegmentNumber/ImagePositionPatient bijections within their DimensionOrganizationUID; source index values are never repaired",
        "sidecar": "Optional md5hashes.csv: exact Filename/MD5Hash columns and complete unique safe-basename coverage of all original DICOM files",
        "coordinates": "DICOM LPS pixel centres; affine input order is column,row,slice",
        "semantics": "Source segment geometry only; whole-vertebra masks are not tumor masks; no absence inferred from empty or unlabelled voxels."}


def diagnosis_contract():
    return {"version":DIAGNOSIS_VERSION,"geometry_contract":contract(),
        "policy":"All geometry, pixels, source identity and checksums remain mandatory. Only dimension ordinal/nominal-value conflicts are collected rather than immediately raised; any conflict quarantines the result and prevents production eligibility.",
        "dimension_scope":"DimensionOrganizationUID and DimensionIndexPointer; never reset at segment boundaries",
        "source_repair":False,"clinical_truth_verified":False}


def _text(value, label):
    _require(isinstance(value, str) and bool(value.strip()), "Missing " + label)
    return value.strip()


def _int(value, label, minimum=1):
    try:
        number = int(value)
    except (ValueError, TypeError, OverflowError):
        raise GeometryAuditError("Invalid integer " + label) from None
    _require(not isinstance(value, bool) and str(value).strip() == str(number)
             and number >= minimum, "Invalid integer " + label)
    return number


def _uid(value, label):
    value = _text(str(value or ""),label)
    _require(len(value)<=64 and re.fullmatch(r"[0-9]+(?:\.[0-9]+)*",value)
             and all(len(part)==1 or not part.startswith("0") for part in value.split(".")),"Invalid "+label)
    return value


def _vector(value, size, label, positive=False):
    try:
        out = np.asarray([float(v) for v in value], dtype=np.float64)
    except (ValueError, TypeError, OverflowError):
        raise GeometryAuditError("Invalid " + label) from None
    _require(out.shape == (size,) and bool(np.isfinite(out).all())
             and (not positive or bool((out > 0).all())), "Invalid " + label)
    return out


def _close(a, b, label, atol=POSITION_ATOL_MM):
    _require(np.asarray(a).shape == np.asarray(b).shape
             and bool(np.allclose(a, b, rtol=0, atol=atol)), label)


def _orientation(value):
    iop = _vector(value, 6, "ImageOrientationPatient")
    u, v = iop[:3], iop[3:]
    _close([np.dot(u,u), np.dot(v,v), np.dot(u,v)], [1,1,0],
           "ImageOrientationPatient is not orthonormal", ORIENTATION_ATOL)
    normal = np.cross(u,v)
    normal /= np.linalg.norm(normal)
    return iop, normal


def _one(ds, name):
    sequence = getattr(ds, name, None)
    _require(sequence is not None and len(sequence) == 1, "Require one " + name)
    return sequence[0]


def _fg(frame, shared, sequence, attribute):
    values = []
    for group in (frame, shared):
        if hasattr(group, sequence):
            item = _one(group, sequence)
            _require(hasattr(item, attribute), "Missing " + attribute)
            values.append(getattr(item, attribute))
    _require(values, "Missing functional-group " + attribute)
    if len(values) == 2:
        _close(_vector(values[0], len(values[0]), attribute),
               _vector(values[1], len(values[1]), attribute),
               "Conflicting shared/per-frame " + attribute,
               ORIENTATION_ATOL if attribute == "ImageOrientationPatient" else SPACING_ATOL_MM)
    return values[0]


def _input(path, key, observed):
    _require(path.is_file() and not path.is_symlink(), "Input must be a regular file")
    before = path.stat()
    raw = path.read_bytes()
    after = path.stat()
    _require((before.st_size,before.st_mtime_ns) == (after.st_size,after.st_mtime_ns)
             and len(raw) == after.st_size, "Input changed while reading")
    current = {"path": path, "sha256": _sha(raw), "bytes": len(raw), "mtime_ns":after.st_mtime_ns}
    _require(key not in observed or observed[key] == current,"Input changed between evidence reads")
    observed[key] = current
    return raw


def _series_files(directory, prefix, observed):
    paths = sorted(p for p in directory.rglob("*") if p.is_file() or p.is_symlink())
    sidecar = directory/"md5hashes.csv"
    dicoms = []
    for path in paths:
        current = path
        while current != directory:
            _require(not current.is_symlink(),"Symlink in DICOM source directory")
            current = current.parent
        if path != sidecar:
            _require(path.suffix.lower()==".dcm","Unexpected non-DICOM source artifact")
            dicoms.append(path)
    _require(len({path.name for path in dicoms})==len(dicoms),"Duplicate DICOM basename in sidecar scope")
    if not sidecar.exists():
        return dicoms,{"present":False,"validated_files":0}
    raw = _input(sidecar,prefix+"/md5hashes.csv",observed)
    try:
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
        _require(tuple(reader.fieldnames or ())==("Filename","MD5Hash"),"Unexpected md5hashes.csv columns")
        expected = {}
        for row in reader:
            _require(set(row)=={"Filename","MD5Hash"} and all(isinstance(v,str) for v in row.values()),"Invalid MD5 sidecar row")
            name,value = row["Filename"],row["MD5Hash"]
            _require(name and name not in expected and not any(c in name for c in "/\\")
                     and name not in {".",".."} and Path(name).name==name
                     and bool(re.fullmatch(r"[0-9a-fA-F]{32}",value)),"Unsafe/duplicate MD5 sidecar filename or digest")
            expected[name] = value.lower()
        _require(set(expected)=={path.name for path in dicoms},"MD5 sidecar DICOM coverage differs")
        for path in dicoms:
            payload = _input(path,prefix+"/"+path.relative_to(directory).as_posix(),observed)
            _require(hashlib.md5(payload).hexdigest()==expected[path.name],"MD5 sidecar checksum mismatch")
    except UnicodeError as exc:
        raise GeometryAuditError("Invalid MD5 sidecar encoding") from exc
    return dicoms,{"present":True,"validated_files":len(dicoms)}


def _dicom(raw, expected_class):
    try:
        import pydicom
    except ImportError:
        raise RuntimeError("CT geometry audit requires the optional ct dependencies (pydicom)") from None
    try:
        ds = pydicom.dcmread(io.BytesIO(raw), force=False)
    except Exception as exc:
        raise GeometryAuditError("Cannot read DICOM evidence: " + type(exc).__name__) from exc
    _require(str(getattr(ds, "SOPClassUID", "")) == expected_class, "Unsupported SOP Class")
    meta = getattr(ds, "file_meta", None)
    _require(meta is not None and str(getattr(meta,"TransferSyntaxUID","")) in NATIVE_LE,
             "Only native implicit/explicit little-endian pixels are supported")
    _require(str(getattr(meta,"MediaStorageSOPClassUID","")) == expected_class
             and str(getattr(meta,"MediaStorageSOPInstanceUID","")) == str(getattr(ds,"SOPInstanceUID","")),
             "File-meta SOP identity mismatch")
    return ds


def _common(ds, expected, series, modality):
    _require(str(getattr(ds,"PatientID","")) == expected["patient_id"], "PatientID mismatch")
    _require(str(getattr(ds,"StudyInstanceUID","")) == expected["study_uid"], "Study UID mismatch")
    _require(str(getattr(ds,"SeriesInstanceUID","")) == expected[series], "Series UID mismatch")
    _require(str(getattr(ds,"Modality","")) == modality, "Modality mismatch")
    uid = _uid(getattr(ds,"SOPInstanceUID",""), "SOP Instance UID")
    frame = _uid(getattr(ds,"FrameOfReferenceUID",""), "Frame Of Reference UID")
    rows,cols = _int(getattr(ds,"Rows",None),"Rows"),_int(getattr(ds,"Columns",None),"Columns")
    _require(rows*cols <= 40_000_000 and _int(getattr(ds,"SamplesPerPixel",None),"SamplesPerPixel") == 1
             and str(getattr(ds,"PhotometricInterpretation","")) == "MONOCHROME2", "Unsupported pixel grid or photometric interpretation")
    _require(hasattr(ds,"PixelData"), "PixelData is missing")
    return uid,frame,rows,cols


def _ct_slice(path, key, expected, observed):
    raw = _input(path,key,observed)
    ds = _dicom(raw,CT_STORAGE)
    uid,frame,rows,cols = _common(ds,expected,"ct_series_uid","CT")
    _require(_int(getattr(ds,"NumberOfFrames",1),"CT NumberOfFrames") == 1, "Enhanced/multiframe CT is unsupported")
    _require(int(getattr(ds,"BitsAllocated",0)) == 16 and 1 <= int(getattr(ds,"BitsStored",0)) <= 16
             and int(getattr(ds,"HighBit",-1)) == int(ds.BitsStored)-1
             and int(getattr(ds,"PixelRepresentation",-1)) in (0,1), "Unsupported CT stored-pixel encoding")
    _require(len(ds.PixelData) == rows*cols*2, "CT PixelData length differs from declared single frame")
    iop,normal = _orientation(getattr(ds,"ImageOrientationPatient",None))
    ipp = _vector(getattr(ds,"ImagePositionPatient",None),3,"ImagePositionPatient")
    spacing = _vector(getattr(ds,"PixelSpacing",None),2,"PixelSpacing",positive=True)
    try:
        slope,intercept = float(ds.RescaleSlope),float(ds.RescaleIntercept)
    except (AttributeError,ValueError,TypeError):
        raise GeometryAuditError("Missing or invalid CT rescale") from None
    _require(math.isfinite(slope) and slope != 0 and math.isfinite(intercept), "Nonfinite or zero CT rescale")
    unit = str(getattr(ds,"RescaleType","")).strip()
    _require(unit in ("","HU"), "CT rescale unit is not HU")
    _require(not hasattr(ds,"ModalityLUTSequence"), "CT Modality LUT requires a separate conversion contract")
    try:
        pixels = ds.pixel_array
    except Exception as exc:
        raise GeometryAuditError("CT pixel decode failed: " + type(exc).__name__) from exc
    _require(pixels.shape == (rows,cols) and pixels.dtype.kind in "iu", "CT decoded pixel shape/type differs")
    hu = pixels.astype(np.float64)*slope+intercept
    _require(bool(np.isfinite(hu).all()), "Nonfinite rescaled CT values")
    return {"path":key,"sop_uid":uid,"frame_of_reference_uid":frame,"rows":rows,"columns":cols,
        "image_orientation_patient":iop.tolist(),"image_position_patient":ipp.tolist(),
        "pixel_spacing_row_column_mm":spacing.tolist(),"rescale_slope":slope,"rescale_intercept":intercept,
        "rescale_type_declared":unit or None,"rescaled_range":[float(hu.min()),float(hu.max())],
        "stored_pixels_sha256":_sha(f"ct-stored-i32le-1\0{cols}\0{rows}\0".encode()+pixels.astype("<i4").tobytes()),
        "rescaled_pixels_sha256":_sha(f"ct-rescaled-f64le-1\0{cols}\0{rows}\0".encode()+hu.astype("<f8").tobytes()),
        "slice_thickness_mm":float(ds.SliceThickness) if hasattr(ds,"SliceThickness") else None,
        "spacing_between_slices_mm":float(ds.SpacingBetweenSlices) if hasattr(ds,"SpacingBetweenSlices") else None},normal


def _reference(item, known):
    uid = str(getattr(item,"ReferencedSOPInstanceUID",""))
    _require(str(getattr(item,"ReferencedSOPClassUID","")) == CT_STORAGE and uid in known,
             "Unknown or non-CT referenced SOP")
    _require(not hasattr(item,"ReferencedFrameNumber"), "A source CT reference cannot select a multiframe frame")
    return uid


def _map_grid(mask, frame_iop, frame_spacing, position, ct):
    """Prove a complete one-to-one pixel-centre mapping, then only reindex."""
    ct_iop = np.asarray(ct["image_orientation_patient"],dtype=float)
    ct_spacing = np.asarray(ct["pixel_spacing_row_column_mm"],dtype=float)[::-1]
    ct_origin = np.asarray(ct["image_position_patient"],dtype=float)
    ct_axes = np.column_stack((ct_iop[:3],ct_iop[3:]))
    seg_axes = np.column_stack((frame_iop[:3],frame_iop[3:]))
    relation = ct_axes.T@seg_axes
    matrix = np.rint(relation).astype(int)
    _require(bool(np.isin(matrix,[-1,0,1]).all())
             and bool((np.abs(matrix).sum(axis=0)==1).all())
             and bool((np.abs(matrix).sum(axis=1)==1).all()),
             "SEG orientation is not a signed permutation of original CT grid")
    _close(seg_axes,ct_axes@matrix,"SEG orientation requires rotation/shear outside exact grid reindexing",ORIENTATION_ATOL)
    seg_spacing = np.asarray(frame_spacing,dtype=float)[::-1]
    _close(seg_spacing,np.abs(matrix).T@ct_spacing,"SEG pixel spacing requires scaling of original CT grid",SPACING_ATOL_MM)
    ct_size = np.array([ct["columns"],ct["rows"]],dtype=int)
    seg_size = np.array([mask.shape[1],mask.shape[0]],dtype=int)
    _require(bool((np.abs(matrix)@seg_size==ct_size).all()),"SEG grid is cropped or not full original CT extent")
    offset = np.where(matrix.sum(axis=1)<0,ct_size-1,0)
    ct_basis = ct_axes*ct_spacing
    origin_index = np.linalg.lstsq(ct_basis,position-ct_origin,rcond=None)[0]
    _close(origin_index,offset,"SEG origin requires noninteger/subpixel or cropped grid translation",GRID_INDEX_ATOL)
    seg_basis = seg_axes*seg_spacing
    corners = np.array([[0,0],[seg_size[0]-1,0],[0,seg_size[1]-1],[seg_size[0]-1,seg_size[1]-1]],dtype=float).T
    mapped_corners = matrix@corners+offset[:,None]
    _require(bool((mapped_corners>=0).all()) and bool((mapped_corners<ct_size[:,None]).all()),
             "SEG mapped grid extends outside original CT")
    residual = position[:,None]+seg_basis@corners-(ct_origin[:,None]+ct_basis@mapped_corners)
    maximum = float(np.max(np.linalg.norm(residual,axis=0)))
    _require(maximum<=POSITION_ATOL_MM,"SEG physical corner grid differs from its referenced CT SOP plane")
    # Array axes are row,column, whereas the proved matrix uses column,row.
    source_axes = np.argmax(np.abs(matrix),axis=1)
    mapped = mask.transpose((1-int(source_axes[1]),1-int(source_axes[0])))
    if matrix[1,source_axes[1]]<0:
        mapped = mapped[::-1,:]
    if matrix[0,source_axes[0]]<0:
        mapped = mapped[:,::-1]
    mapped = np.ascontiguousarray(mapped,dtype=np.uint8)
    _require(mapped.shape==(ct["rows"],ct["columns"])
             and int(np.count_nonzero(mapped))==int(np.count_nonzero(mask)),"SEG integer reindexing changed mask cardinality")
    return mapped,{"seg_column_row_to_ct_column_row":matrix.tolist(),
        "ct_column_row_offset":offset.tolist(),"maximum_corner_lps_residual_mm":maximum,
        "maximum_corner_component_residual_mm":float(np.abs(residual).max()),
        "maximum_offset_integer_residual_pixels":float(np.abs(origin_index-offset).max()),
        "interpolation":False,"full_grid_bijection":True}


def _audit(ct_dir, seg_path, expected, *, diagnostic=False):
    observed = {}
    paths,ct_checksum = _series_files(ct_dir,"ct",observed)
    seg_files,seg_checksum = _series_files(seg_path.parent,"seg",observed)
    _require(seg_files==[seg_path],"SEG source directory must contain exactly the supplied SEG DICOM")
    _require(len(paths) == expected["ct_instance_count"] and 2 <= len(paths) <= 10000,
             "CT instance count differs from expected complete series")
    rows = []
    for path in paths:
        current = path
        while current != ct_dir:
            _require(not current.is_symlink(), "Symlink in CT input")
            current = current.parent
        row,normal = _ct_slice(path,"ct/"+path.relative_to(ct_dir).as_posix(),expected,observed)
        rows.append(row)
    base = rows[0]
    iop,normal = _orientation(base["image_orientation_patient"])
    frame = base["frame_of_reference_uid"]
    by_uid = {}
    for row in rows:
        _require(row["sop_uid"] not in by_uid, "Duplicate CT SOP Instance UID")
        _require(row["frame_of_reference_uid"] == frame and (row["rows"],row["columns"]) == (base["rows"],base["columns"]),
                 "CT frame-of-reference or dimensions differ")
        _close(row["image_orientation_patient"],iop,"CT orientations differ",ORIENTATION_ATOL)
        _close(row["pixel_spacing_row_column_mm"],base["pixel_spacing_row_column_mm"],"CT pixel spacings differ",SPACING_ATOL_MM)
        by_uid[row["sop_uid"]] = row
    rows.sort(key=lambda row:float(np.dot(row["image_position_patient"],normal)))
    positions = np.asarray([row["image_position_patient"] for row in rows])
    distances = positions@normal
    steps = np.diff(distances)
    _require(bool((steps > POSITION_ATOL_MM).all()), "Duplicate/reversed CT slice positions")
    spacing_z = float(np.median(steps))
    _close(steps,np.full_like(steps,spacing_z),"Nonuniform CT slice spacing")
    _close(positions,positions[0]+np.outer(distances-distances[0],normal),
           "CT slice positions drift within the image plane (unsupported gantry tilt)")
    for index,row in enumerate(rows):
        row["slice_index"] = index
        value = row["spacing_between_slices_mm"]
        if value is not None:
            _require(math.isfinite(value), "Invalid SpacingBetweenSlices")
            _close([abs(value)],[spacing_z],"Declared SpacingBetweenSlices differs from positions")
        if row["slice_thickness_mm"] is not None:
            _require(math.isfinite(row["slice_thickness_mm"]) and row["slice_thickness_mm"]>0,"Invalid SliceThickness")
    affine = np.eye(4)
    ps = base["pixel_spacing_row_column_mm"]
    affine[:3,0],affine[:3,1],affine[:3,2],affine[:3,3] = iop[:3]*ps[1],iop[3:]*ps[0],normal*spacing_z,positions[0]
    seg = _dicom(_input(seg_path,"seg/"+seg_path.name,observed),SEG_STORAGE)
    seg_uid,seg_frame,nrows,ncols = _common(seg,expected,"seg_series_uid","SEG")
    _require(seg_uid not in by_uid and seg_frame == frame,
             "SEG identity/frame-of-reference differs from CT")
    _require(str(getattr(seg,"SegmentationType","")) == "BINARY", "Only BINARY SEG is supported; FRACTIONAL/LABELMAP are rejected")
    _require([int(getattr(seg,k,-1)) for k in ["BitsAllocated","BitsStored","HighBit","PixelRepresentation"]] == [1,1,0,0],
             "Unsupported binary SEG pixel encoding")
    frames = _int(getattr(seg,"NumberOfFrames",None),"SEG NumberOfFrames")
    _require(frames*nrows*ncols <= 512_000_000, "SEG decoded size exceeds bounded audit scope")
    expected_bytes = (frames*nrows*ncols+7)//8
    _require(len(seg.PixelData) == expected_bytes+(expected_bytes%2), "SEG bit-packed length differs from declared frames")
    _require(expected_bytes%2 == 0 or seg.PixelData[-1] == 0, "Nonzero SEG even-length padding")
    try:
        masks = seg.pixel_array
    except Exception as exc:
        raise GeometryAuditError("SEG pixel decode failed: " + type(exc).__name__) from exc
    if frames == 1 and masks.ndim == 2:
        masks = masks[np.newaxis,...]
    _require(masks.shape == (frames,nrows,ncols) and bool(np.isin(masks,[0,1]).all()), "SEG pixels are not declared binary frames")
    declared = getattr(seg,"SegmentSequence",None)
    _require(declared is not None and 1 <= len(declared) <= 1000, "Missing/bounded SegmentSequence")
    segments = {}
    for item in declared:
        number = _int(getattr(item,"SegmentNumber",None),"SegmentNumber")
        _require(number not in segments, "Duplicate SegmentNumber")
        algorithm = str(getattr(item,"SegmentAlgorithmType",""))
        _require(algorithm in {"MANUAL","AUTOMATIC","SEMIAUTOMATIC"}, "Unsupported/missing SegmentAlgorithmType")
        segments[number] = {"segment_number":number,"label":_text(str(getattr(item,"SegmentLabel","")),"SegmentLabel"),
            "algorithm_type":algorithm,"algorithm_name":str(getattr(item,"SegmentAlgorithmName","")) or None,
            "frame_count":0,"nonempty_frame_count":0,"segmented_voxels":0,"ct_slice_indices":[],
            "source_label_is_medical_tumor_truth":False}
    global_series = _one(seg,"ReferencedSeriesSequence")
    _require(str(getattr(global_series,"SeriesInstanceUID","")) == expected["ct_series_uid"], "Global SEG source series differs")
    instances = getattr(global_series,"ReferencedInstanceSequence",None)
    _require(instances is not None and len(instances)>0, "Missing global referenced CT instance inventory")
    global_uids = [_reference(item,by_uid) for item in instances]
    _require(len(global_uids) == len(set(global_uids)), "Duplicate global referenced SOP")
    # No unrecognised image-reference UID is allowed elsewhere in the SEG.
    for element in seg.iterall():
        if int(element.tag) == 0x00081155:
            _require(str(element.value) in by_uid, "Unknown referenced SOP anywhere in SEG")
    shared = _one(seg,"SharedFunctionalGroupsSequence")
    functional = getattr(seg,"PerFrameFunctionalGroupsSequence",None)
    _require(functional is not None and len(functional)==frames, "SEG functional-group frame count differs")
    dimensions = getattr(seg,"DimensionIndexSequence",None)
    _require(dimensions is not None and len(dimensions)==2, "Require segment and position dimension indices")
    organizations = getattr(seg,"DimensionOrganizationSequence",None)
    _require(organizations is not None and len(organizations)>0,"Missing DimensionOrganizationSequence")
    organization_uids = [_text(str(getattr(item,"DimensionOrganizationUID","")),"DimensionOrganizationUID") for item in organizations]
    _require(len(set(organization_uids))==len(organization_uids),"Duplicate dimension organization UID")
    pointers = [int(getattr(item,"DimensionIndexPointer",0)) for item in dimensions]
    _require(set(pointers) == {0x0062000B,0x00200032}, "Unsupported SEG dimension index pointers")
    for item,pointer in zip(dimensions,pointers,strict=True):
        _require(str(getattr(item,"DimensionOrganizationUID","")) in organization_uids,"Unknown dimension organization UID")
        _require(int(getattr(item,"FunctionalGroupPointer",0)) == (0x0062000A if pointer==0x0062000B else 0x00209113),
                 "Dimension index functional-group pointer differs")
    ordinal_to_value = [dict(),dict()]
    value_to_ordinal = [dict(),dict()]
    dimension_observations = [[],[]]
    occupied,seen_pairs = {},set()
    frame_rows = []
    overlap_assignments = 0
    for index,(fg,mask) in enumerate(zip(functional,masks,strict=True)):
        segment_id = _int(getattr(_one(fg,"SegmentIdentificationSequence"),"ReferencedSegmentNumber",None),"ReferencedSegmentNumber")
        _require(segment_id in segments, "Frame references unknown segment")
        source = _one(_one(fg,"DerivationImageSequence"),"SourceImageSequence")
        source_uid = _reference(source,by_uid)
        _require(source_uid in global_uids, "Frame source omitted from global referenced series")
        spatial_preserved = str(source.SpatialLocationsPreserved) if hasattr(source,"SpatialLocationsPreserved") else None
        _require(spatial_preserved in (None,"YES"), "SEG declares changed source spatial locations")
        ct = by_uid[source_uid]
        frame_iop,_ = _orientation(_fg(fg,shared,"PlaneOrientationSequence","ImageOrientationPatient"))
        frame_spacing = _vector(_fg(fg,shared,"PixelMeasuresSequence","PixelSpacing"),2,"SEG PixelSpacing",positive=True)
        for group in (fg,shared):
            if hasattr(group,"PixelMeasuresSequence"):
                measure = _one(group,"PixelMeasuresSequence")
                for attr,expected_value in (("SpacingBetweenSlices",spacing_z),("SliceThickness",ct["slice_thickness_mm"])):
                    if hasattr(measure,attr):
                        value = float(getattr(measure,attr))
                        _require(math.isfinite(value) and value>0,"Invalid SEG "+attr)
                        if expected_value is not None:
                            _close([value],[expected_value],"SEG "+attr+" differs from original CT")
        position = _vector(_fg(fg,shared,"PlanePositionSequence","ImagePositionPatient"),3,"SEG position")
        mapped_mask,grid_mapping = _map_grid(mask,frame_iop,frame_spacing,position,ct)
        pair = (segment_id,source_uid)
        _require(pair not in seen_pairs, "Duplicate segment/source CT frame")
        seen_pairs.add(pair)
        content = _one(fg,"FrameContentSequence")
        ordinals = getattr(content,"DimensionIndexValues",None)
        _require(ordinals is not None and len(ordinals)==2,"Missing/mismatched frame dimension indices")
        for d,(pointer,ordinal) in enumerate(zip(pointers,ordinals,strict=True)):
            ordinal = _int(ordinal,"DimensionIndexValue")
            semantic = segment_id if pointer==0x0062000B else tuple(position.tolist())
            consistent = ordinal_to_value[d].get(ordinal,semantic)==semantic and value_to_ordinal[d].get(semantic,ordinal)==ordinal
            if not diagnostic:
                _require(consistent,"Frame dimension indices contradict segment or referenced CT position")
            dimension_observations[d].append({"frame_index":index,"segment_number":segment_id,
                "source_ct_sop_uid":source_uid,"source_ct_slice_index":ct["slice_index"],
                "ordinal":ordinal,"nominal_value":list(semantic) if isinstance(semantic,tuple) else semantic})
            ordinal_to_value[d].setdefault(ordinal,semantic)
            value_to_ordinal[d].setdefault(semantic,ordinal)
        count = int(np.count_nonzero(mask))
        current = segments[segment_id]
        current["frame_count"]+=1;current["nonempty_frame_count"]+=int(count>0);current["segmented_voxels"]+=count
        current["ct_slice_indices"].append(ct["slice_index"])
        binary = mapped_mask.astype(bool,copy=False)
        if source_uid not in occupied:
            occupied[source_uid] = binary.copy()
        else:
            overlap_assignments += int(np.count_nonzero(occupied[source_uid]&binary))
            occupied[source_uid] |= binary
        frame_rows.append({"frame_index":index,"segment_number":segment_id,"source_ct_sop_uid":source_uid,
            "source_ct_slice_index":ct["slice_index"],"image_position_patient":position.tolist(),
            "image_orientation_patient":frame_iop.tolist(),"pixel_spacing_row_column_mm":frame_spacing.tolist(),
            "source_spatial_locations_preserved":spatial_preserved,"grid_mapping":grid_mapping,
            "dimension_index_values":[int(v) for v in ordinals],"segmented_pixels":count,
            "binary_pixels_sha256":_sha(f"seg-binary-u8-1\0{ncols}\0{nrows}\0".encode()+mask.astype(np.uint8).tobytes()),
            "mapped_ct_binary_pixels_sha256":_sha(f"seg-mapped-ct-binary-u8-1\0{ct['columns']}\0{ct['rows']}\0".encode()+mapped_mask.tobytes())})
    _require(all(item["frame_count"]>0 for item in segments.values()), "Declared segment has no frames")
    if str(getattr(seg,"SegmentsOverlap","UNDEFINED")) == "NO":
        _require(overlap_assignments==0, "SEG declares no overlap but segment masks overlap")
    for item in segments.values():
        item["ct_slice_indices"].sort()
    dimension_issues = []
    for dimension_index,observations in enumerate(dimension_observations):
        by_ordinal,by_nominal = {},{}
        for observation in observations:
            nominal = observation["nominal_value"]
            nominal = tuple(nominal) if isinstance(nominal,list) else nominal
            by_ordinal.setdefault(observation["ordinal"],[]).append(observation)
            by_nominal.setdefault(nominal,[]).append(observation)
        for kind,groups in (("same_index_different_nominal_value",by_ordinal),
                            ("same_nominal_value_different_indices",by_nominal)):
            for members in groups.values():
                values = {tuple(x["nominal_value"]) if isinstance(x["nominal_value"],list) else x["nominal_value"] for x in members}
                indices = {x["ordinal"] for x in members}
                if (len(values)>1 if kind=="same_index_different_nominal_value" else len(indices)>1):
                    dimension_issues.append({"kind":kind,"dimension_index":dimension_index,
                        "dimension_organization_uid":str(dimensions[dimension_index].DimensionOrganizationUID),
                        "dimension_index_pointer":pointers[dimension_index],
                        "observations":members})
    _require(diagnostic or not dimension_issues,"Frame dimension indices contradict segment or referenced CT position")
    manifest_inputs = {}
    for key,item in sorted(observed.items()):
        path = item["path"]
        _require(path.stat().st_mtime_ns == item["mtime_ns"] and _sha(path.read_bytes()) == item["sha256"], "Input changed during audit")
        manifest_inputs[key] = {"sha256":item["sha256"],"bytes":item["bytes"]}
    report = {"version":DIAGNOSIS_VERSION if diagnostic else VERSION,
        "status":"quarantined" if dimension_issues else "passed","geometry_verified":True,
        "expected":expected,"source":{"patient_id":expected["patient_id"],"study_uid":expected["study_uid"],
            "ct_series_uid":expected["ct_series_uid"],"seg_series_uid":expected["seg_series_uid"],"frame_of_reference_uid":frame},
        "ct":{"instance_count":len(rows),"rows":base["rows"],"columns":base["columns"],
            "slice_spacing_mm":spacing_z,"pixel_spacing_row_column_mm":ps,"image_orientation_patient":iop.tolist(),
            "normal":normal.tolist(),"first_voxel_lps_mm":positions[0].tolist(),
            "affine_column_row_slice_to_lps_mm":affine.tolist(),"ordering":"increasing dot(ImagePositionPatient,cross(IOP-row,IOP-column))",
            "rescale_type_explicit_hu_slices":sum(r["rescale_type_declared"]=="HU" for r in rows),
            "rescale_type_unspecified_slices":sum(r["rescale_type_declared"] is None for r in rows),
            "rescaled_values_are_clinically_calibrated_hu":False,"slices":rows},
        "seg":{"sop_uid":seg_uid,"segmentation_type":"BINARY","frame_count":frames,
            "rows":nrows,"columns":ncols,"mapping_policy":"full-grid integer signed permutation; no interpolation",
            "segment_count":len(segments),"global_referenced_ct_instances":len(global_uids),
            "distinct_ct_slices_with_seg_frames":len(occupied),"empty_frame_count":sum(r["segmented_pixels"]==0 for r in frame_rows),
            "overlapping_assignments_beyond_first":overlap_assignments,"frames":frame_rows},
        "segments":[segments[key] for key in sorted(segments)],
        "semantics":{"reference_unit":"source segment mask on referenced CT grid","whole_vertebra_mask_is_tumor_mask":False,
            "empty_mask_or_unannotated_voxels_prove_absence":False,"medical_truth_verified":False,
            "normal_or_negative_labels_created":0,"sft_rows_created":0,"model_calls":0,"training_started":False},
        "checksum_sidecars":{"ct":ct_checksum,"seg":seg_checksum},
        "input_manifest":{"contract":diagnosis_contract() if diagnostic else contract(),"files":manifest_inputs},"inputs_unchanged":True}
    if diagnostic:
        report.update({"dimension_indices_consistent":not dimension_issues,"dimension_index_issues":dimension_issues,
            "production_eligible":False,"diagnostic_only":True,
            "source_indices_repaired":False,"dicom_conformance_certified":False})
    return report


def _run_patient(ct_dir, seg_path, expected, output, *, diagnostic):
    _require(isinstance(expected,dict) and set(expected)==REQUIRED,"Expected identity/count fields differ")
    expected = dict(expected)
    for key in REQUIRED-{"ct_instance_count"}:
        expected[key] = _text(expected[key],key)
        if key!="patient_id":
            expected[key] = _uid(expected[key],key)
    _require(type(expected["ct_instance_count"]) is int and expected["ct_instance_count"]>=2,"Invalid expected CT instance count")
    _require(expected["ct_series_uid"]!=expected["seg_series_uid"],"CT and SEG series identities must differ")
    ct_dir,seg_path = Path(ct_dir).resolve(strict=True),Path(seg_path).resolve(strict=True)
    _require(ct_dir.is_dir() and seg_path.is_file() and not seg_path.is_relative_to(ct_dir),"CT directory and SEG file must be distinct")
    destination = None
    if output is not None:
        destination = Path(output).absolute()
        _require(not destination.exists() and not any(p.is_symlink() for p in (destination,*destination.parents)),"Audit output must be a new nonsymlink directory")
        _require(not destination.is_relative_to(ct_dir) and not ct_dir.is_relative_to(destination)
                 and not destination.is_relative_to(seg_path.parent) and not seg_path.is_relative_to(destination),
                 "Audit output overlaps immutable inputs")
    try:
        report = _audit(ct_dir,seg_path,expected,diagnostic=diagnostic)
    except GeometryAuditError:
        raise
    except (AttributeError,KeyError,TypeError,ValueError,IndexError,OverflowError) as exc:
        raise GeometryAuditError("Unsupported or inconsistent DICOM source: " + type(exc).__name__) from exc
    if destination is not None:
        destination.parent.mkdir(parents=True,exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".spine-geometry-",dir=destination.parent))
        try:
            payload = _encoded(report)
            (stage/"audit.json").write_bytes(payload)
            (stage/"manifest.json").write_bytes(_encoded({"version":report["version"],"input_manifest":report["input_manifest"],
                "artifacts":{"audit.json":{"sha256":_sha(payload),"bytes":len(payload)}}}))
            # Linux no-replace publication avoids races or overwriting evidence.
            from .fracatlas_benchmark import _publish
            _publish(stage,destination)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    return report


def audit_patient(ct_dir: Path, seg_path: Path, expected: dict, output: Path | None = None) -> dict:
    """Strict audit: all dimension contradictions raise without source repair.

    ``output=None`` is read-only. Otherwise the output must be a new directory;
    it receives audit.json and manifest.json, never images or masks.
    """
    return _run_patient(ct_dir,seg_path,expected,output,diagnostic=False)


def diagnose_patient(ct_dir: Path, seg_path: Path, expected: dict, output: Path | None = None) -> dict:
    """Geometry-only diagnosis: collect dimension conflicts and quarantine.

    Every other strict identity, checksum, pixel and spatial check remains
    mandatory. No switch can turn inconsistent indices into a passed result.
    Original indices and full frame observations are retained without repair.
    """
    return _run_patient(ct_dir,seg_path,expected,output,diagnostic=True)
