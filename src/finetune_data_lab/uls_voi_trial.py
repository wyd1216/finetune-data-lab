"""One pinned, development-only ULS lesion VOI localization trial.

The recipe operates on source voxel indices. It never supplies physical units,
clinical HU calibration, patient identity, or independent medical reference truth.
"""
from __future__ import annotations

import ctypes
import errno
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import struct
import tempfile

import numpy as np
from PIL import Image, __version__ as PILLOW_VERSION

VERSION = "uls-source-lesion-voi-localization-trial-1"
SPLIT = "development_evaluation_only"
QUESTION = ("请定位这张预定位 CT 横断面图中的骨病灶区域。仅输出四整数数组 "
            "[xmin,ymin,xmax,ymax]，坐标以完整图像左上角为原点，x 向右、y 向下，"
            "按图像宽高归一化至 0–1000；最小边向下取整，最大边向上取整。")
SOURCE_PINS = {
    "manifest.json": "3d3e3592bb27aa480a113b60217f97a60e0ba970b4d825b07a0a518d103b7e3e",
    "ct-original.nii.gz": "b22451387e9c85dab114ba4364278b825136d4ae809561a185a57ba34eda7a56",
    "label-original.nii.gz": "91fe2a53d03d9e0b258180cbabe3f70ec671b84a40836bfca7816d381c140280",
}
MAX_BYTES = 100_000_000
MAX_VOXELS = 25_000_000
NATIVE_TOLERANCE = 1e-6
_TYPES = {2: ("u1", 8), 4: ("i2", 16), 8: ("i4", 32), 16: ("f4", 32),
          64: ("f8", 64), 256: ("i1", 8), 512: ("u2", 16), 768: ("u4", 32)}


class TrialError(ValueError):
    """A source, bounded format, native grid or derived artifact differs."""


def _require(condition, message):
    if not condition:
        raise TrialError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _lines(rows):
    return b"".join((json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                              allow_nan=False) + "\n").encode() for r in rows)


def _json(path):
    def pairs(items):
        result = {}
        for k, v in items:
            _require(k not in result, "Duplicate JSON key")
            result[k] = v
        return result
    try:
        return json.loads(path.read_bytes(), object_pairs_hook=pairs,
                          parse_constant=lambda _: (_ for _ in ()).throw(TrialError("Nonfinite JSON")))
    except (ValueError, UnicodeError) as exc:
        raise TrialError("Invalid JSON artifact: " + path.name) from exc


def _path(path):
    raw = Path(path).absolute()
    _require(not any(p.is_symlink() for p in (raw, *raw.parents)), "Symlink/alias path is forbidden")
    return Path(os.path.abspath(raw))


def _root(path):
    path = _path(path)
    _require(path.is_dir(), "Missing asset directory")
    return path


def _file(root, name):
    _require(isinstance(name, str) and name and "\\" not in name, "Invalid artifact path")
    p = PurePosixPath(name)
    _require(not p.is_absolute() and p.as_posix() == name and all(x not in (".", "..") for x in p.parts),
             "Unsafe artifact path")
    path = root / name
    _require(not any(p.is_symlink() for p in (path, *path.parents)) and path.is_file(),
             "Missing file or symlink in asset: " + name)
    return path


def _snapshot(root):
    result = {}
    for p in sorted(root.rglob("*")):
        _require(not p.is_symlink(), "Symlink inside immutable asset")
        if p.is_dir():
            continue
        _require(p.is_file(), "Unsupported asset file")
        before = p.stat()
        h = hashlib.sha256()
        with p.open("rb") as f:
            while b := f.read(1 << 20):
                h.update(b)
        after = p.stat()
        _require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                 "Asset changed while reading")
        result[p.relative_to(root).as_posix()] = {"bytes": after.st_size, "sha256": h.hexdigest(),
                                                "mtime_ns": after.st_mtime_ns}
    return result


def _inventory(snapshot):
    return {name: {k: v for k, v in pin.items() if k != "mtime_ns"} for name, pin in snapshot.items()}


def contract():
    return {"version": VERSION, "purpose": "evaluation_only", "split": SPLIT,
        "implementation_sha256": _sha(Path(__file__).read_bytes()), "source_pins": dict(SOURCE_PINS),
        "source_lesion_id": "bone_00002_lesion_01", "requested_targets": 1,
        "selection": "greatest positive mask area over all k, tie lowest zero-based k; no replacement",
        "plane": "CT[:,:,k].T and mask[:,:,k].T; column=i,row=j; no flips, rotation or interpolation",
        "mask_components": "retain every foreground component on selected plane in one total reference box; no lesion counting",
        "question": QUESTION,
        "geometry": "nonzero outer pixel edges [min_col,min_row,max_col+1,max_row+1]; minima floor/maxima ceil on 0..1000 grid",
        "display": {"numeric_interval": [-500, 1500], "mapping": "floor(clip((scaled+500)/2000,0,1)*255+0.5)",
                    "mode": "L", "format": "PNG", "clinical_HU_calibration_verified": False},
        "nifti_scope": "n+1 NIfTI-1, scalar 3D or dim4=1 singleton, bounded gzip/payload, consistent coded qform/sform, positive diagonal RAS native grid",
        "max_nifti_bytes": MAX_BYTES, "max_voxels": MAX_VOXELS,
        "native_affine_tolerance": NATIVE_TOLERANCE, "comparison_unit": "original native coordinate unit, never assumed mm",
        "input_policy": "clean PNG plus common question only; mask, boxes and provenance are reference sidecars",
        "metric_geometry_verified": False, "clinical_truth_verified": False,
        "visual_answerability_independently_verified": False, "training_eligible": False,
        "new_training_rows": 0, "reliable_patient_count": None, "model_calls": 0,
        "training_started": False, "numpy_version": np.__version__, "pillow_version": PILLOW_VERSION}


def _load_nifti(path):
    """Decode the narrow, explicitly supported source grid without changing it."""
    _require(path.stat().st_size <= MAX_BYTES, "Compressed NIfTI bound exceeded")
    try:
        with gzip.open(path, "rb") as f:
            data = f.read(MAX_BYTES + 1)
            _require(len(data) <= MAX_BYTES and f.read(1) == b"", "Decoded NIfTI bound exceeded")
    except (EOFError, OSError) as exc:
        raise TrialError("Invalid/truncated NIfTI gzip") from exc
    _require(len(data) >= 352, "Truncated NIfTI header")
    endian = "<" if struct.unpack_from("<i", data)[0] == 348 else ">"
    _require(struct.unpack_from(endian + "i", data)[0] == 348 and data[344:348] == b"n+1\0",
             "Only NIfTI-1 n+1 single-file format supported")
    unpack = lambda fmt, off: struct.unpack_from(endian + fmt, data, off)
    dim = unpack("8h", 40)
    _require(dim[0] in (3, 4) and all(n > 0 for n in dim[1:4]) and all(n == 1 for n in dim[4:]),
             "Only scalar spatial volume with optional singleton fourth axis supported")
    shape = tuple(dim[1:4]); count = math.prod(shape)
    _require(count <= MAX_VOXELS, "NIfTI voxel bound exceeded")
    datatype, bitpix = unpack("2h", 70)
    _require(datatype in _TYPES and bitpix == _TYPES[datatype][1], "Unsupported scalar datatype/bitpix")
    dtype = np.dtype(endian + _TYPES[datatype][0])
    offset, slope, intercept = unpack("3f", 108)
    _require(math.isfinite(offset) and offset == int(offset) and offset >= 352,
             "Invalid vox_offset")
    offset = int(offset)
    _require(len(data) == offset + count * dtype.itemsize, "NIfTI payload length differs from shape")
    _require(data[348:352] == b"\0\0\0\0" and not any(data[352:offset]),
             "NIfTI extensions outside this source recipe")
    pixdim = unpack("8f", 76)
    _require(np.isfinite(pixdim).all() and all(v > 0 for v in pixdim[1:4]) and pixdim[0] == 1,
             "Invalid source pixdim/qfac")
    units = data[123]
    _require((units & 7) in (0, 1, 2, 3), "Unsupported native spatial units")
    qcode, scode = unpack("2h", 252)
    _require(1 <= qcode <= 5 and 1 <= scode <= 5, "Both coded qform and sform required")
    b, c, d = unpack("3f", 256); origin = unpack("3f", 268)
    srows = np.array(unpack("12f", 280), dtype=np.float64).reshape(3, 4)
    _require(np.isfinite([b, c, d, *origin]).all() and np.isfinite(srows).all(),
             "Nonfinite source affine fields")
    norm = b*b + c*c + d*d
    _require(norm <= 1.00001, "Invalid qform quaternion")
    if 1 - norm < 1e-7:
        _require(norm > 0, "Invalid qform quaternion")
        b, c, d = np.array([b, c, d]) / math.sqrt(norm); a = 0.
    else:
        a = math.sqrt(1 - norm)
    rotation = np.array([[a*a+b*b-c*c-d*d, 2*b*c-2*a*d, 2*b*d+2*a*c],
        [2*b*c+2*a*d, a*a+c*c-b*b-d*d, 2*c*d-2*a*b],
        [2*b*d-2*a*c, 2*c*d+2*a*b, a*a+d*d-c*c-b*b]])
    qform = np.eye(4); qform[:3, :3] = rotation @ np.diag(pixdim[1:4]); qform[:3, 3] = origin
    sform = np.eye(4); sform[:3] = srows
    _require(np.allclose(qform, sform, atol=NATIVE_TOLERANCE, rtol=0), "qform/sform disagree in native coordinates")
    diagonal = np.diag(np.diag(sform[:3, :3]))
    _require(np.all(np.diag(diagonal) > 0) and np.allclose(sform[:3, :3], diagonal, atol=NATIVE_TOLERANCE, rtol=0)
             and np.allclose(np.diag(diagonal), pixdim[1:4], atol=NATIVE_TOLERANCE, rtol=0),
             "Only positive diagonal RAS native grids supported")
    _require(math.isfinite(slope) and (slope == 0 or math.isfinite(intercept)), "Invalid active NIfTI scaling")
    effective = (1., 0.) if slope == 0 else (float(slope), float(intercept))
    raw = np.frombuffer(data, dtype=dtype, offset=offset, count=count).reshape(shape, order="F")
    _require(np.isfinite(raw).all(), "Nonfinite source scalar pixels")
    values = raw.astype(np.float64) * effective[0] + effective[1]
    _require(np.isfinite(values).all(), "Nonfinite scaled source pixels")
    header = {"dim": list(dim), "shape_ijk": list(shape), "datatype": datatype, "bitpix": bitpix,
        "endianness": "little" if endian == "<" else "big", "vox_offset": offset,
        "pixdim_raw": list(pixdim), "xyzt_units_raw": units, "spatial_units_code": units & 7,
        "qform_code": qcode, "sform_code": scode, "quaternion_bcd_raw": list(unpack("3f", 256)),
        "qoffset_raw": list(origin), "srow_raw": srows.tolist(), "affine_RAS_native": sform.tolist(),
        "spacing_native": list(pixdim[1:4]), "spacing_mm": None,
        "scl_slope_raw": float(slope), "scl_inter_raw": float(intercept) if math.isfinite(intercept) else str(intercept),
        "effective_slope": effective[0], "effective_intercept": effective[1],
        "decoded_bytes": len(data), "decoded_sha256": _sha(data), "payload_sha256": _sha(data[offset:]),
        "clinical_HU_calibration_verified": False, "metric_geometry_verified": False}
    return values, header


def _source(source):
    before = _snapshot(source); inventory = _inventory(before)
    for name, digest in SOURCE_PINS.items():
        _require(name in before and before[name]["sha256"] == digest, "Fixed source checksum differs: " + name)
    manifest = _json(_file(source, "manifest.json"))
    expected = {"version": "uls-bone-voi-original-probe-1", "purpose": "evaluation_development_only",
        "source_record": 10035161, "source_version": "1.0.1", "source_lesion_id": "bone_00002_lesion_01",
        "training_eligible": False, "production_eligible": False, "native_voxel_pairing_passed": True,
        "metric_geometry_verified": False, "reliable_patient_count": None, "original_exam_count": None}
    _require(all(k in manifest and manifest[k] == v for k, v in expected.items()), "Source identity/purpose differs")
    files = manifest.get("files")
    _require(isinstance(files, dict) and files == {k: v for k, v in inventory.items() if k != "manifest.json"},
             "Source manifest inventory/bytes differ")
    for name in files:
        _file(source, name)
    ct, ct_header = _load_nifti(_file(source, "ct-original.nii.gz"))
    mask, mask_header = _load_nifti(_file(source, "label-original.nii.gz"))
    _require(ct.shape == mask.shape, "Source CT/mask shape differs")
    for key in ("qform_code", "sform_code", "spatial_units_code"):
        _require(ct_header[key] == mask_header[key], "Source CT/mask coordinate declarations differ")
    _require(np.allclose(ct_header["affine_RAS_native"], mask_header["affine_RAS_native"],
                         atol=NATIVE_TOLERANCE, rtol=0), "Source CT/mask affine differs")
    _require(np.isin(mask, [0., 1.]).all(), "Source mask must be exactly binary after scaling")
    mask = mask.astype(np.uint8)
    _require(bool(mask.any()), "Empty mask cannot create a localization or negative reference")
    return before, ct, mask, ct_header, mask_header


def _png(pixels):
    buffer = io.BytesIO(); Image.fromarray(pixels).save(buffer, format="PNG", compress_level=9)
    return buffer.getvalue()


def _derive(source):
    source = _root(source)
    before, ct, mask, ct_header, mask_header = _source(source)
    areas = mask.sum(axis=(0, 1), dtype=np.int64)
    k = int(np.argmax(areas))
    plane, target = ct[:, :, k].T, mask[:, :, k].T
    height, width = target.shape
    columns = np.flatnonzero(target.any(axis=0)); rows = np.flatnonzero(target.any(axis=1))
    pixel = [int(columns[0]), int(rows[0]), int(columns[-1])+1, int(rows[-1])+1]
    normalized = [(v*1000//size if i < 2 else (v*1000 + size - 1)//size)
                  for i, (v, size) in enumerate(zip(pixel, [width, height, width, height], strict=True))]
    pixels = np.floor(np.clip((plane + 500.)/2000., 0, 1)*255. + .5).astype(np.uint8)
    image, reference = "images/sample-000.png", "reference_masks/sample-000.png"
    image_png, mask_png = _png(pixels), _png(target)
    foreground = plane[target.astype(bool)]
    display = {"source_numeric_interval": [-500, 1500], "selected_numeric_range": [float(plane.min()), float(plane.max())],
        "whole_fraction_below_interval": float(np.mean(plane < -500)), "whole_fraction_above_interval": float(np.mean(plane > 1500)),
        "target_fraction_below_interval": float(np.mean(foreground < -500)), "target_fraction_above_interval": float(np.mean(foreground > 1500)),
        "target_fraction_inside_interval": float(np.mean((foreground >= -500) & (foreground <= 1500))),
        "width": width, "height": height, "clinical_HU_calibration_verified": False,
        "crop": False, "flip": False, "rotation": False, "interpolation": False, "mask_overlay": False}
    answer = json.dumps(normalized, separators=(",", ":"))
    sample = {"id": "sample-000", "split": SPLIT, "training_eligible": False,
        "images": [image], "image_sha256": _sha(image_png), "qa": {"question": QUESTION, "answer": answer},
        "reference": {"reference_mask": reference, "mask_sha256": _sha(mask_png),
            "mask_pixels_sha256": _sha(target.tobytes()), "pixel_bbox": pixel, "normalized_bbox": normalized,
            "source_k_index": k, "segmented_pixels": int(areas[k]), "display_receipt": display,
            "source_ct_sha256": SOURCE_PINS["ct-original.nii.gz"], "source_label_sha256": SOURCE_PINS["label-original.nii.gz"],
            "source_lesion_id": "bone_00002_lesion_01", "source_prefix": "bone_00002",
            "patient_id": None, "original_exam_id": None, "all_selected_mask_components_retained": True,
            "visual_target_uniqueness_independently_verified": False, "clinical_truth_verified": False}}
    trl = {"prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTION}]}],
           "completion": [{"role": "assistant", "content": [{"type": "text", "text": answer}]}], "images": [image]}
    factory = {"conversations": [{"from": "human", "value": "<image>" + QUESTION}, {"from": "gpt", "value": answer}], "images": [image]}
    report = {"version": VERSION, "purpose": "evaluation_only", "status": "complete", "split": SPLIT,
        "accepted": 1, "rejected": 0, "requested_targets": 1, "source_manifest_sha256": SOURCE_PINS["manifest.json"],
        "selected_k_index": k, "all_k_positive_mask_areas": [int(x) for x in areas],
        "source_ct_header": ct_header, "source_mask_header": mask_header,
        "source_files": _inventory(before), "native_voxel_pairing_verified": True, "metric_geometry_verified": False,
        "clinical_HU_calibration_verified": False, "clinical_truth_verified": False,
        "visual_answerability_independently_verified": False, "prelocalized_VOI": True,
        "selection_uses_reference_mask": True, "blind_scan_detection_verified": False,
        "reliable_patient_count": None, "source_lesion_references": 1, "training_eligible": False,
        "new_training_rows": 0, "model_calls": 0, "network_requests": 0, "training_started": False,
        "source_use_eligibility_determined": False, "source_local_filename_extra_verified": False,
        "source_entire_archive_MD5_verified": False, "source_license": "CC BY-NC-SA4.0",
        "source_prefix_development_reservation": "bone_00002",
        "limitations": ["One source-conditioned prelocalized VOI from a known development source; no reliable patient/exam identity.",
            "Unknown spatial units remain unknown; no clinical size, physical mask volume or HU calibration is inferred.",
            "Source labels do not establish independent medical truth or visual completeness/unique target answerability.",
            "Maximum-reference-area slice selection is not blind scan-level detection or independent final testing.",
            "No negative labels, disease diagnosis, training rows or downstream training benefit are created."]}
    artifacts = {image: image_png, reference: mask_png, "accepted.jsonl": _lines([sample]),
        "eval.jsonl": _lines([{k: sample[k] for k in ("id", "split", "training_eligible", "images", "qa")}]),
        "trl/eval.jsonl": _lines([trl]), "llamafactory/eval.jsonl": _lines([factory]),
        "contract.json": _encoded(contract()), "trial.json": _encoded(report)}
    _require(_snapshot(source) == before, "Immutable source changed during derivation")
    return report, artifacts


def _publish(stage, output):
    library = ctypes.CDLL(None, use_errno=True)
    operation = getattr(library, "renameat2", None)
    _require(operation is not None, "Atomic no-replace publication requires Linux renameat2")
    operation.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    operation.restype = ctypes.c_int
    if operation(-100, os.fsencode(stage), -100, os.fsencode(output), 1):
        code = ctypes.get_errno()
        if code in (errno.EEXIST, errno.ENOTEMPTY):
            raise FileExistsError("Trial output exists; choose a new version")
        raise OSError(code, os.strerror(code), str(output))


def build_trial(source: Path, output: Path) -> dict:
    """Publish a new evaluation-only package without changing source evidence."""
    source, output = _root(source), _path(output)
    _require(not output.exists(), "Trial output must be new; overwrite forbidden")
    _require(not output.is_relative_to(source) and not source.is_relative_to(output), "Output overlaps source")
    report, artifacts = _derive(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    _path(output)
    stage = Path(tempfile.mkdtemp(prefix=".uls-voi-trial-", dir=output.parent))
    try:
        for name, raw in artifacts.items():
            p = stage / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(raw)
        files = {n: {"bytes": len(b), "sha256": _sha(b)} for n, b in sorted(artifacts.items())}
        manifest = {"version": VERSION, "purpose": "evaluation_only", "contract": contract(), "files": files,
                    "fullset_sha256": _sha(_encoded(files)), "new_training_rows": 0, "training_eligible": False}
        (stage / "manifest.json").write_bytes(_encoded(manifest))
        _path(output)
        _publish(stage, output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return report


def verify_trial(source: Path, trial: Path) -> dict:
    """Recompute source selection, pixels, answers, adapters and exact manifest."""
    source, trial = _root(source), _root(trial)
    _require(not trial.is_relative_to(source) and not source.is_relative_to(trial), "Trial overlaps source")
    before = _snapshot(trial); raw = _file(trial, "manifest.json").read_bytes(); manifest = _json(trial / "manifest.json")
    _require(raw == _encoded(manifest) and set(manifest) == {"version", "purpose", "contract", "files", "fullset_sha256", "new_training_rows", "training_eligible"},
             "Invalid trial manifest fields/encoding")
    _require(manifest["version"] == VERSION and manifest["purpose"] == "evaluation_only" and manifest["contract"] == contract()
             and manifest["training_eligible"] is False and manifest["new_training_rows"] == 0, "Trial contract/purpose differs")
    files = manifest["files"]
    _require(isinstance(files, dict) and "manifest.json" not in files and manifest["fullset_sha256"] == _sha(_encoded(files))
             and _inventory(before) == files | {"manifest.json": {"bytes": len(raw), "sha256": _sha(raw)}}, "Trial inventory/bytes differ")
    report, expected = _derive(source)
    _require(set(expected) == set(files), "Trial artifact coverage differs")
    for name, payload in expected.items():
        _require(_file(trial, name).read_bytes() == payload, "Source-relative replay differs: " + name)
    _require(_snapshot(trial) == before, "Trial changed during verification")
    return {"version": VERSION, "status": "passed", "purpose": "evaluation_only", "split": SPLIT,
        "accepted": report["accepted"], "rejected": report["rejected"], "requested_targets": 1,
        "trial_manifest_sha256": _sha(raw), "source_manifest_sha256": SOURCE_PINS["manifest.json"],
        "source_unchanged": True, "trial_unchanged": True, "native_voxel_pairing_verified": True,
        "metric_geometry_verified": False, "clinical_HU_calibration_verified": False,
        "clinical_truth_verified": False, "visual_answerability_independently_verified": False,
        "training_eligible": False, "new_training_rows": 0, "model_calls": 0, "training_started": False}
