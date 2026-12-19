"""Bounded, bomb-resistant NIfTI loader wrapping optional ``nibabel`` (``.[io3d]``).

Protects callers against:
- Gzip decompression bombs (checked via magic bytes, including renamed files,
  using chunked ``zlib.decompressobj`` streaming before full allocation or
  calling ``nibabel.load``).
- Corrupt, truncated, or oversized NIfTI-1 / NIfTI-2 headers (``sizeof_hdr``,
  magic, negative/zero dimensions, voxel count cap, datatype/bitpix validation,
  ``vox_offset`` bounds, extension size cap, and payload length check).
- Implicit ``float64`` 4x RAM bloat via native-dtype loading from
  ``img.dataobj`` (bypassing ``img.get_fdata()`` when unscaled or when the
  caller requests native dtype).
- Non-finite/singular affines and optional oblique / non-RAS rejections.
"""
from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_MAX_BYTES = 100_000_000
DEFAULT_MAX_COMPRESSED_BYTES = 100_000_000
DEFAULT_MAX_VOXELS = 25_000_000
DEFAULT_MAX_EXTENSION_BYTES = 1_048_576
_STREAM_CHUNK_BYTES = 64 * 1024
_GZIP_MAGIC = b"\x1f\x8b"
_NIFTI1_HEADER_SIZE = 348
_NIFTI1_MIN_OFFSET = 352
_NIFTI2_HEADER_SIZE = 540
_NIFTI2_MIN_OFFSET = 544
_NIFTI1_SINGLE_MAGIC = b"n+1\x00"
_NIFTI2_SINGLE_MAGIC = b"n+2\x00\r\n\x1a\n"

# Standard scalar NIfTI datatype codes mapped to (numpy_code, expected_bitpix).
_NIFTI_DTYPES: dict[int, tuple[str, int]] = {
    2: ("u1", 8),      # UINT8
    4: ("i2", 16),     # INT16
    8: ("i4", 32),     # INT32
    16: ("f4", 32),    # FLOAT32
    64: ("f8", 64),    # FLOAT64
    256: ("i1", 8),    # INT8
    512: ("u2", 16),   # UINT16
    768: ("u4", 32),   # UINT32
    1024: ("i8", 64),  # INT64
    1280: ("u8", 64),  # UINT64
}


def _import_nibabel():
    try:
        import nibabel as nib
    except ImportError as exc:
        raise ImportError(
            "nibabel is required for NIfTI loading; install optional extra with "
            "`pip install '.[io3d]'` or `uv sync --extra io3d`."
        ) from exc
    return nib


def _is_gzip_suffix(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(".nii.gz") or name.endswith(".gz")


def _validate_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def inspect_nifti_header(
    header_bytes: bytes,
    *,
    total_bytes: int | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_voxels: int = DEFAULT_MAX_VOXELS,
    require_no_extensions: bool = False,
    max_extension_bytes: int = DEFAULT_MAX_EXTENSION_BYTES,
    require_exact_size: bool = False,
) -> dict[str, Any]:
    """Validate raw NIfTI-1 or NIfTI-2 header bytes before loading voxel data."""
    _validate_positive_int(max_bytes, "max_bytes")
    _validate_positive_int(max_voxels, "max_voxels")
    if isinstance(max_extension_bytes, bool) or not isinstance(max_extension_bytes, int) or max_extension_bytes < 0:
        raise ValueError(f"max_extension_bytes must be a non-negative integer, got {max_extension_bytes!r}")
    if len(header_bytes) < _NIFTI1_MIN_OFFSET:
        raise ValueError(f"Truncated NIfTI header ({len(header_bytes)} bytes)")

    hdr_le = struct.unpack_from("<i", header_bytes, 0)[0]
    hdr_be = struct.unpack_from(">i", header_bytes, 0)[0]

    if hdr_le == _NIFTI1_HEADER_SIZE or hdr_be == _NIFTI1_HEADER_SIZE:
        header_version = 1
        endian = "<" if hdr_le == _NIFTI1_HEADER_SIZE else ">"
        min_offset = _NIFTI1_MIN_OFFSET
        if header_bytes[344:348] != _NIFTI1_SINGLE_MAGIC:
            raise ValueError("Only single-file NIfTI-1 (n+1) format is supported")
        dim = struct.unpack_from(endian + "8h", header_bytes, 40)
        datatype, bitpix = struct.unpack_from(endian + "2h", header_bytes, 70)
        pixdim = struct.unpack_from(endian + "8f", header_bytes, 76)
        vox_offset_raw, slope, inter = struct.unpack_from(endian + "3f", header_bytes, 108)
        qform_code, sform_code = struct.unpack_from(endian + "2h", header_bytes, 252)
        extender = header_bytes[348:352]
        if not math.isfinite(vox_offset_raw) or vox_offset_raw != int(vox_offset_raw):
            raise ValueError(f"Invalid NIfTI-1 vox_offset: {vox_offset_raw!r}")
        vox_offset = int(vox_offset_raw)
    elif hdr_le == _NIFTI2_HEADER_SIZE or hdr_be == _NIFTI2_HEADER_SIZE:
        header_version = 2
        endian = "<" if hdr_le == _NIFTI2_HEADER_SIZE else ">"
        min_offset = _NIFTI2_MIN_OFFSET
        if len(header_bytes) < _NIFTI2_MIN_OFFSET:
            raise ValueError(f"Truncated NIfTI-2 header ({len(header_bytes)} bytes)")
        if header_bytes[4:12] != _NIFTI2_SINGLE_MAGIC:
            raise ValueError("Only single-file NIfTI-2 (n+2) format is supported")
        datatype, bitpix = struct.unpack_from(endian + "2h", header_bytes, 12)
        dim = struct.unpack_from(endian + "8q", header_bytes, 16)
        pixdim = struct.unpack_from(endian + "8d", header_bytes, 104)
        vox_offset = struct.unpack_from(endian + "q", header_bytes, 168)[0]
        slope, inter = struct.unpack_from(endian + "2d", header_bytes, 176)
        qform_code, sform_code = struct.unpack_from(endian + "2i", header_bytes, 344)
        extender = header_bytes[540:544]
    else:
        raise ValueError(f"Unsupported or corrupt NIfTI sizeof_hdr ({hdr_le} / {hdr_be})")

    ndim = int(dim[0])
    if ndim < 1 or ndim > 7:
        raise ValueError(f"Invalid NIfTI ndim: {ndim}")
    active_dims = tuple(int(n) for n in dim[1 : ndim + 1])
    if any(n <= 0 for n in active_dims):
        raise ValueError(f"NIfTI dimensions must be positive, got {active_dims}")
    if any(int(n) < 0 for n in dim[ndim + 1 :]):
        raise ValueError(f"NIfTI unused dimensions must be non-negative, got {dim}")

    voxel_count = math.prod(active_dims)
    if voxel_count > max_voxels:
        raise ValueError(f"NIfTI voxel count {voxel_count} exceeds max_voxels ({max_voxels})")

    if datatype not in _NIFTI_DTYPES:
        raise ValueError(f"Unsupported NIfTI datatype code: {datatype}")
    np_code, expected_bitpix = _NIFTI_DTYPES[datatype]
    if bitpix != expected_bitpix:
        raise ValueError(f"NIfTI bitpix {bitpix} does not match datatype {datatype} (expected {expected_bitpix})")

    if vox_offset < min_offset:
        raise ValueError(f"NIfTI vox_offset {vox_offset} is smaller than header minimum {min_offset}")
    ext_bytes = vox_offset - min_offset
    has_extensions = extender[0] != 0 or ext_bytes > 0
    if require_no_extensions and has_extensions:
        raise ValueError("NIfTI header extensions are disallowed")
    if ext_bytes > max_extension_bytes:
        raise ValueError(f"NIfTI extension size {ext_bytes} exceeds max_extension_bytes ({max_extension_bytes})")

    if math.isinf(slope) or math.isinf(inter):
        raise ValueError(f"Non-finite NIfTI intensity scaling slope={slope!r}, inter={inter!r}")
    if math.isnan(inter) and slope not in (0.0, 1.0) and not math.isnan(slope):
        raise ValueError("Non-finite NIfTI intensity intercept with active slope")

    itemsize = expected_bitpix // 8
    payload_bytes = voxel_count * itemsize
    expected_total_bytes = vox_offset + payload_bytes
    if payload_bytes > max_bytes or expected_total_bytes > max_bytes:
        raise ValueError(
            f"NIfTI expected size {expected_total_bytes} bytes exceeds max_bytes ({max_bytes})"
        )

    if total_bytes is not None:
        if total_bytes < expected_total_bytes:
            raise ValueError(
                f"Truncated NIfTI payload: got {total_bytes} bytes, expected at least {expected_total_bytes}"
            )
        if require_exact_size and total_bytes != expected_total_bytes:
            raise ValueError(
                f"NIfTI payload length mismatch: got {total_bytes} bytes, expected {expected_total_bytes}"
            )

    if any(math.isinf(v) or math.isnan(v) for v in pixdim):
        raise ValueError("Non-finite NIfTI pixdim values")

    return {
        "header_version": header_version,
        "endian": endian,
        "ndim": ndim,
        "shape": active_dims,
        "voxel_count": voxel_count,
        "datatype": int(datatype),
        "bitpix": int(bitpix),
        "disk_dtype": np.dtype(endian + np_code).name,
        "vox_offset": vox_offset,
        "has_extensions": has_extensions,
        "extension_bytes": ext_bytes,
        "slope": None if math.isnan(slope) else float(slope),
        "inter": None if math.isnan(inter) else float(inter),
        "qform_code": int(qform_code),
        "sform_code": int(sform_code),
        "payload_bytes": payload_bytes,
        "expected_total_bytes": expected_total_bytes,
    }


def _read_gzip_bounded(
    path: Path,
    *,
    max_bytes: int,
    max_voxels: int,
    require_no_extensions: bool,
    max_extension_bytes: int,
    require_exact_size: bool = False,
) -> tuple[bytes, dict[str, Any]]:
    """Stream-decompress a gzip file with strict byte cap and early header check."""
    chunks: list[bytes] = []
    total = 0
    header_info: dict[str, Any] | None = None
    header_buf = bytearray()

    def _consume(piece: bytes) -> None:
        nonlocal total, header_info
        if not piece:
            return
        total += len(piece)
        if total > max_bytes:
            raise ValueError(f"Decompressed NIfTI exceeds max_bytes ({max_bytes})")
        chunks.append(piece)
        if header_info is None:
            header_buf.extend(piece)
            if len(header_buf) >= _NIFTI2_MIN_OFFSET:
                header_info = inspect_nifti_header(
                    bytes(header_buf[:_NIFTI2_MIN_OFFSET]),
                    total_bytes=None,
                    max_bytes=max_bytes,
                    max_voxels=max_voxels,
                    require_no_extensions=require_no_extensions,
                    max_extension_bytes=max_extension_bytes,
                )
            elif len(header_buf) >= _NIFTI1_MIN_OFFSET:
                hdr_le = struct.unpack_from("<i", header_buf, 0)[0]
                hdr_be = struct.unpack_from(">i", header_buf, 0)[0]
                if hdr_le == _NIFTI1_HEADER_SIZE or hdr_be == _NIFTI1_HEADER_SIZE:
                    header_info = inspect_nifti_header(
                        bytes(header_buf[:_NIFTI1_MIN_OFFSET]),
                        total_bytes=None,
                        max_bytes=max_bytes,
                        max_voxels=max_voxels,
                        require_no_extensions=require_no_extensions,
                        max_extension_bytes=max_extension_bytes,
                    )
                elif hdr_le != _NIFTI2_HEADER_SIZE and hdr_be != _NIFTI2_HEADER_SIZE:
                    raise ValueError(f"Unsupported or corrupt NIfTI sizeof_hdr ({hdr_le} / {hdr_be})")
        if header_info is not None and require_exact_size and total > header_info["expected_total_bytes"]:
            expected = header_info["expected_total_bytes"]
            raise ValueError(
                f"NIfTI payload length mismatch: got more than {expected} bytes, expected {expected}"
            )

    decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        with path.open("rb") as fh:
            while True:
                raw_chunk = fh.read(_STREAM_CHUNK_BYTES)
                if not raw_chunk:
                    break
                pending = raw_chunk
                while pending:
                    remaining = max_bytes - total
                    if header_info is not None and require_exact_size:
                        expected_remaining = header_info["expected_total_bytes"] - total
                        if expected_remaining < 0:
                            expected = header_info["expected_total_bytes"]
                            raise ValueError(
                                f"NIfTI payload length mismatch: got more than {expected} bytes, expected {expected}"
                            )
                        remaining = min(remaining, expected_remaining)
                    step_cap = (
                        min(remaining + 1, _NIFTI2_MIN_OFFSET - len(header_buf))
                        if header_info is None
                        else min(remaining + 1, 1024 * 1024)
                    )
                    out = decompressor.decompress(pending, step_cap)
                    _consume(out)
                    if decompressor.unconsumed_tail:
                        pending = decompressor.unconsumed_tail
                    elif decompressor.eof:
                        unused = decompressor.unused_data
                        if not unused:
                            pending = b""
                            break
                        if len(unused) >= 2 and unused[:2] != _GZIP_MAGIC:
                            raise ValueError("Invalid trailing bytes after gzip stream")
                        if len(unused) == 1 and unused != _GZIP_MAGIC[:1]:
                            raise ValueError("Invalid trailing byte after gzip stream")
                        if len(unused) == 1:
                            nxt = fh.read(_STREAM_CHUNK_BYTES)
                            if not nxt:
                                raise ValueError("Truncated trailing gzip member header")
                            unused = unused + nxt
                            if unused[:2] != _GZIP_MAGIC:
                                raise ValueError("Invalid trailing bytes after gzip stream")
                        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
                        pending = unused
                    else:
                        pending = b""
        tail = decompressor.flush()
        _consume(tail)
    except zlib.error as exc:
        raise ValueError(f"Invalid or corrupt gzip stream: {exc}") from exc

    if not decompressor.eof:
        raise ValueError("Truncated gzip stream (missing EOF trailer)")
    if header_info is None:
        raise ValueError(f"Truncated NIfTI header ({total} bytes)")
    return b"".join(chunks), header_info


def _affine_geometry(affine: np.ndarray, *, oblique_tol: float) -> dict[str, Any]:
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError("Invalid NIfTI spatial transform (non-finite or wrong shape)")
    linear = affine[:3, :3].astype(np.float64, copy=False)
    if np.linalg.matrix_rank(linear) != 3:
        raise ValueError("Invalid NIfTI spatial transform (singular affine)")
    zooms = np.linalg.norm(linear, axis=0)
    if np.any(zooms <= 0):
        raise ValueError("Invalid NIfTI spatial transform (zero axis zoom)")
    rot = linear / zooms
    is_orthonormal = bool(
        np.allclose(rot.T @ rot, np.eye(3), atol=oblique_tol, rtol=0.0)
        and abs(abs(float(np.linalg.det(rot))) - 1.0) <= oblique_tol
    )
    is_ras_orthonormal = bool(
        is_orthonormal and np.allclose(rot, np.eye(3), atol=oblique_tol, rtol=0.0)
    )
    # An axis-aligned 90-degree permutation has exactly one non-zero entry per column.
    is_oblique = bool(np.any(np.sum(np.abs(rot) > oblique_tol, axis=0) > 1))
    return {
        "is_orthonormal": is_orthonormal,
        "is_ras_orthonormal": is_ras_orthonormal,
        "is_oblique": is_oblique,
    }


def _has_nontrivial_scaling(header_info: dict[str, Any]) -> bool:
    slope = header_info["slope"]
    inter = header_info["inter"]
    slope_active = slope is not None and slope not in (0.0, 1.0)
    inter_active = inter is not None and inter != 0.0
    return slope_active or inter_active


def load_nifti_safe(
    path: str | Path,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_voxels: int = DEFAULT_MAX_VOXELS,
    max_compressed_bytes: int = DEFAULT_MAX_COMPRESSED_BYTES,
    native_dtype: bool = True,
    apply_scaling: bool = True,
    require_no_extensions: bool = False,
    max_extension_bytes: int = DEFAULT_MAX_EXTENSION_BYTES,
    require_ras_orthonormal: bool = False,
    oblique_tol: float = 1e-4,
    require_exact_size: bool = False,
    canonical: bool = False,
    as_dtype: np.dtype | type | str | None = None,
) -> tuple[np.ndarray, Any, np.ndarray, dict[str, Any]]:
    """Safely load a NIfTI-1/2 file with bomb guards and optional native dtype.

    Returns ``(array, header, affine, metadata)``.
    """
    _validate_positive_int(max_bytes, "max_bytes")
    _validate_positive_int(max_voxels, "max_voxels")
    _validate_positive_int(max_compressed_bytes, "max_compressed_bytes")

    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"NIfTI file not found: {target}")
    file_size = target.stat().st_size

    with target.open("rb") as fh:
        prefix = fh.read(_NIFTI2_MIN_OFFSET)
    has_gzip_magic = prefix[:2] == _GZIP_MAGIC
    has_gzip_suffix = _is_gzip_suffix(target)
    if has_gzip_suffix and not has_gzip_magic:
        raise ValueError(f"File {target.name!r} has gzip suffix but invalid gzip magic bytes")

    if has_gzip_magic:
        if file_size > max_compressed_bytes:
            raise ValueError(
                f"Compressed NIfTI size {file_size} bytes exceeds max_compressed_bytes ({max_compressed_bytes})"
            )
        # Validate gzip streams and header bounds before importing or invoking nibabel.
        raw_bytes, header_info = _read_gzip_bounded(
            target,
            max_bytes=max_bytes,
            max_voxels=max_voxels,
            require_no_extensions=require_no_extensions,
            max_extension_bytes=max_extension_bytes,
            require_exact_size=require_exact_size,
        )
        # Re-validate total decoded byte length against header expectation.
        header_info = inspect_nifti_header(
            raw_bytes[: min(len(raw_bytes), _NIFTI2_MIN_OFFSET)],
            total_bytes=len(raw_bytes),
            max_bytes=max_bytes,
            max_voxels=max_voxels,
            require_no_extensions=require_no_extensions,
            max_extension_bytes=max_extension_bytes,
            require_exact_size=require_exact_size,
        )
        compressed_bytes = file_size
    else:
        if file_size > max_bytes:
            raise ValueError(f"Uncompressed NIfTI size {file_size} bytes exceeds max_bytes ({max_bytes})")
        header_info = inspect_nifti_header(
            prefix,
            total_bytes=file_size,
            max_bytes=max_bytes,
            max_voxels=max_voxels,
            require_no_extensions=require_no_extensions,
            max_extension_bytes=max_extension_bytes,
            require_exact_size=require_exact_size,
        )
        raw_bytes = target.read_bytes()
        if len(raw_bytes) > max_bytes:
            raise ValueError(f"Uncompressed NIfTI grew beyond max_bytes ({max_bytes}) during read")
        compressed_bytes = None

    nib = _import_nibabel()
    cls = nib.Nifti1Image if header_info["header_version"] == 1 else nib.Nifti2Image
    image = cls.from_bytes(raw_bytes)

    native_affine = np.asarray(image.affine, dtype=np.float64)
    native_shape = tuple(int(n) for n in image.shape)
    geom = _affine_geometry(native_affine, oblique_tol=oblique_tol)
    if require_ras_orthonormal and not geom["is_ras_orthonormal"]:
        raise ValueError("NIfTI affine is not orthonormal RAS-aligned")

    def _unscaled(dataobj):
        return dataobj.get_unscaled() if hasattr(dataobj, "get_unscaled") else dataobj

    if canonical and not apply_scaling:
        # Reorient the raw unscaled array with cleared slope/inter so nibabel does not
        # implicitly apply scaling and promote to float64 during canonicalization.
        raw_unscaled = np.asarray(_unscaled(image.dataobj))
        unscaled_hdr = image.header.copy()
        unscaled_hdr.set_slope_inter(None, None)
        working = nib.as_closest_canonical(cls(raw_unscaled, image.affine, unscaled_hdr))
    else:
        working = nib.as_closest_canonical(image) if canonical else image
    affine = np.asarray(working.affine, dtype=np.float64)
    has_scaling = _has_nontrivial_scaling(header_info)
    scaled = False

    if as_dtype is not None:
        target_dtype = np.dtype(as_dtype)
        if apply_scaling and has_scaling:
            array = np.asarray(working.get_fdata(dtype=np.float32 if target_dtype == np.float32 else np.float64,
                                                 caching="unchanged"), dtype=target_dtype)
            scaled = True
        else:
            array = np.asarray(_unscaled(working.dataobj), dtype=target_dtype)
    elif native_dtype:
        if apply_scaling and has_scaling:
            # Avoid implicit float64 promotion from nibabel's default dataobj scaling.
            array = np.asarray(working.dataobj, dtype=np.float32)
            scaled = True
        else:
            array = np.asarray(_unscaled(working.dataobj))
    else:
        if apply_scaling:
            array = np.asarray(working.get_fdata(caching="unchanged"))
            scaled = has_scaling
        else:
            array = np.asarray(_unscaled(working.dataobj), dtype=np.float64)

    metadata: dict[str, Any] = {
        **header_info,
        "is_gzip": has_gzip_magic,
        "compressed_bytes": compressed_bytes,
        "decompressed_bytes": len(raw_bytes),
        "native_shape": native_shape,
        "canonical_shape": tuple(int(n) for n in array.shape),
        "native_affine": native_affine,
        "canonical": canonical,
        "loaded_dtype": str(array.dtype),
        "nbytes": int(array.nbytes),
        "scaled": scaled,
        **geom,
    }
    return array, working.header, affine, metadata
