"""Synthetic tests for bomb-resistant NIfTI loading and RRG safe wrappers."""
from __future__ import annotations

import builtins
import gzip
import importlib.util
import struct
import sys
import types
import zlib
from pathlib import Path

import numpy as np
import pytest

from finetune_data_lab.nifti_safe import inspect_nifti_header, load_nifti_safe
from finetune_data_lab import rrg_medgemma, rrg_volume

HAS_NIBABEL = importlib.util.find_spec("nibabel") is not None
requires_nibabel = pytest.mark.skipif(not HAS_NIBABEL, reason="optional io3d extra required")


def _build_nifti1_header(
    shape: tuple[int, ...] = (4, 4, 4),
    *,
    datatype: int = 4,
    bitpix: int = 16,
    vox_offset: float = 352.0,
    slope: float = 1.0,
    inter: float = 0.0,
    extender: bytes = b"\x00\x00\x00\x00",
    magic: bytes = b"n+1\x00",
    sizeof_hdr: int = 348,
    endian: str = "<",
    affine: np.ndarray | None = None,
) -> bytes:
    buf = bytearray(352)
    struct.pack_into(endian + "i", buf, 0, sizeof_hdr)
    dim = [len(shape), *shape] + [1] * (7 - len(shape))
    struct.pack_into(endian + "8h", buf, 40, *dim[:8])
    struct.pack_into(endian + "2h", buf, 70, datatype, bitpix)
    struct.pack_into(endian + "8f", buf, 76, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    struct.pack_into(endian + "3f", buf, 108, vox_offset, slope, inter)
    if affine is None:
        affine = np.eye(4, dtype=np.float32)
    struct.pack_into(endian + "2h", buf, 252, 1, 1)  # qform_code=1, sform_code=1
    struct.pack_into(endian + "3f", buf, 256, 0.0, 0.0, 0.0)
    struct.pack_into(endian + "3f", buf, 268, *[float(v) for v in affine[:3, 3]])
    for r in range(3):
        struct.pack_into(endian + "4f", buf, 280 + r * 16, *[float(v) for v in affine[r, :4]])
    buf[344:348] = magic
    buf[348:352] = extender
    return bytes(buf)


def _write_gzip_bomb(path: Path, header: bytes, zero_payload_bytes: int) -> int:
    """Write a valid compressed gzip file expanding to len(header) + zero_payload_bytes."""
    chunk = b"\x00" * (1024 * 1024)
    remaining = zero_payload_bytes
    with gzip.open(path, "wb", compresslevel=9) as fh:
        fh.write(header)
        while remaining > 0:
            take = min(remaining, len(chunk))
            fh.write(chunk[:take])
            remaining -= take
    return path.stat().st_size


def test_gzip_bomb_113mb_valid_header_rejected_before_allocation(tmp_path: Path, monkeypatch):
    # 512 x 512 x 226 int16 = 59,244,544 voxels = 118,489,088 bytes (~113 MiB)
    payload_bytes = 512 * 512 * 226 * 2
    hdr = _build_nifti1_header((512, 512, 226), datatype=4, bitpix=16)
    bomb = tmp_path / "bomb_113m.nii.gz"
    compressed = _write_gzip_bomb(bomb, hdr, payload_bytes)
    assert compressed < 1_000_000  # tiny on disk, >113 MiB decompressed

    # Must reject BEFORE even attempting to import nibabel!
    real_import = builtins.__import__

    def _forbid_nibabel(name, *args, **kwargs):
        if name == "nibabel" or name.startswith("nibabel."):
            raise AssertionError("nibabel must not be imported before bomb guard passes")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _forbid_nibabel)
    with pytest.raises(ValueError, match="voxel count|max_bytes|exceeds"):
        load_nifti_safe(bomb, max_bytes=100_000_000, max_voxels=25_000_000)


def test_gzip_bomb_forged_small_header_rejected_during_stream(tmp_path: Path, monkeypatch):
    # Header claims tiny 4x4x4 volume, but gzip stream expands to ~113 MiB.
    hdr = _build_nifti1_header((4, 4, 4), datatype=4, bitpix=16)
    bomb = tmp_path / "forged_bomb.nii.gz"
    compressed = _write_gzip_bomb(bomb, hdr, 113 * 1024 * 1024)
    assert compressed < 1_000_000

    # Spy on zlib decompressor so we confirm total decompressed bytes stop right at max_bytes + 1.
    real_decompressobj = zlib.decompressobj
    seen = {"bytes_out": 0}

    class _CountingDecompressor:
        def __init__(self, *args, **kwargs):
            self._inner = real_decompressobj(*args, **kwargs)

        def decompress(self, data, max_length=0):
            out = self._inner.decompress(data, max_length)
            seen["bytes_out"] += len(out)
            return out

        def flush(self):
            out = self._inner.flush()
            seen["bytes_out"] += len(out)
            return out

        @property
        def unconsumed_tail(self):
            return self._inner.unconsumed_tail

        @property
        def unused_data(self):
            return self._inner.unused_data

        @property
        def eof(self):
            return self._inner.eof

    monkeypatch.setattr(zlib, "decompressobj", _CountingDecompressor)
    with pytest.raises(ValueError, match="Decompressed NIfTI exceeds max_bytes"):
        load_nifti_safe(bomb, max_bytes=2 * 1024 * 1024, max_voxels=25_000_000)
    assert seen["bytes_out"] <= 2 * 1024 * 1024 + 1


def test_renamed_gzip_bomb_caught_by_magic_bytes(tmp_path: Path):
    hdr = _build_nifti1_header((4, 4, 4), datatype=4, bitpix=16)
    renamed = tmp_path / "disguised.bin"
    _write_gzip_bomb(renamed, hdr, 4 * 1024 * 1024)
    assert renamed.read_bytes()[:2] == b"\x1f\x8b"
    with pytest.raises(ValueError, match="Decompressed NIfTI exceeds max_bytes"):
        load_nifti_safe(renamed, max_bytes=1024 * 1024)


def test_fake_gzip_suffix_rejected(tmp_path: Path):
    fake = tmp_path / "not_really_gzip.nii.gz"
    hdr = _build_nifti1_header((2, 2, 2), datatype=4, bitpix=16)
    fake.write_bytes(hdr + b"\x00" * (2 * 2 * 2 * 2))
    with pytest.raises(ValueError, match="invalid gzip magic"):
        load_nifti_safe(fake)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"sizeof_hdr": 999}, "sizeof_hdr"),
        ({"magic": b"ni1\x00"}, "single-file NIfTI-1"),
        ({"shape": (4, 0, 4)}, "positive"),
        ({"shape": (4, -2, 4)}, "positive"),
        ({"shape": (1000, 1000, 100)}, "voxel count"),
        ({"datatype": 999, "bitpix": 16}, "Unsupported NIfTI datatype"),
        ({"datatype": 4, "bitpix": 32}, "bitpix"),
        ({"vox_offset": 100.0}, "vox_offset"),
        ({"vox_offset": 352.5}, "vox_offset"),
        ({"vox_offset": 2_000_000.0}, "extension size"),
    ],
)
def test_inspect_nifti_header_rejects_corrupt_headers(kwargs, match):
    hdr = _build_nifti1_header(**kwargs)
    with pytest.raises(ValueError, match=match):
        inspect_nifti_header(hdr, total_bytes=None, max_bytes=100_000_000, max_voxels=25_000_000)


def test_header_extensions_disallowed_when_requested(tmp_path: Path):
    ext_hdr = _build_nifti1_header((2, 2, 2), vox_offset=368.0, extender=b"\x01\x00\x00\x00")
    ext_file = tmp_path / "with_ext.nii"
    ext_file.write_bytes(ext_hdr + b"\x00" * 16 + b"\x00" * 16)
    with pytest.raises(ValueError, match="extensions are disallowed"):
        load_nifti_safe(ext_file, require_no_extensions=True)


def test_truncated_payload_and_trailing_garbage_rejected(tmp_path: Path):
    hdr = _build_nifti1_header((4, 4, 4), datatype=4, bitpix=16)
    short = tmp_path / "short.nii"
    short.write_bytes(hdr + b"\x00" * 10)
    with pytest.raises(ValueError, match="Truncated NIfTI payload"):
        load_nifti_safe(short)

    trailing = tmp_path / "trailing.nii.gz"
    with gzip.open(trailing, "wb") as fh:
        fh.write(hdr + b"\x00" * (4 * 4 * 4 * 2))
    trailing.write_bytes(trailing.read_bytes() + b"JUNK")
    with pytest.raises(ValueError, match="Invalid trailing bytes"):
        load_nifti_safe(trailing)


def test_missing_nibabel_raises_helpful_io3d_error(tmp_path: Path, monkeypatch):
    hdr = _build_nifti1_header((2, 2, 2), datatype=4, bitpix=16)
    sample = tmp_path / "tiny.nii"
    sample.write_bytes(hdr + b"\x00" * 16)

    real_import = builtins.__import__

    def _hide_nibabel(name, *args, **kwargs):
        if name == "nibabel" or name.startswith("nibabel."):
            raise ImportError("No module named 'nibabel'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _hide_nibabel)
    monkeypatch.setitem(sys.modules, "nibabel", None)
    with pytest.raises(ImportError, match=r"\.\[io3d\]"):
        load_nifti_safe(sample)
    with pytest.raises(ImportError, match=r"\.\[io3d\]"):
        rrg_medgemma.phase_images(sample, 2)


@requires_nibabel
def test_native_dtype_avoids_float64_bloat(tmp_path: Path):
    import nibabel as nib

    arr = np.arange(32 * 32 * 32, dtype=np.int16).reshape(32, 32, 32)
    path = tmp_path / "ct_i16.nii.gz"
    nib.save(nib.Nifti1Image(arr, np.eye(4)), str(path))

    native, _hdr, affine, meta = load_nifti_safe(path, native_dtype=True)
    f64, _, _, meta_f64 = load_nifti_safe(path, native_dtype=False)
    assert native.dtype == np.int16
    assert f64.dtype == np.float64
    assert f64.nbytes == 4 * native.nbytes
    assert meta["nbytes"] == native.nbytes
    assert meta_f64["nbytes"] == f64.nbytes
    assert meta["is_ras_orthonormal"] is True
    assert meta["is_oblique"] is False
    assert np.array_equal(native, arr)
    assert np.allclose(affine, np.eye(4))

    arr_f32 = arr.astype(np.float32)
    path_f32 = tmp_path / "ct_f32.nii"
    nib.save(nib.Nifti1Image(arr_f32, np.eye(4)), str(path_f32))
    loaded_f32, _, _, _ = load_nifti_safe(path_f32, native_dtype=True)
    assert loaded_f32.dtype == np.float32
    assert np.array_equal(loaded_f32, arr_f32)


@requires_nibabel
def test_scaling_semantics_and_nifti2_roundtrip(tmp_path: Path):
    import nibabel as nib

    raw = np.arange(64, dtype=np.int16).reshape(4, 4, 4)
    img = nib.Nifti1Image(raw, np.eye(4))
    img.header.set_slope_inter(2.0, -100.0)
    path = tmp_path / "scaled.nii.gz"
    nib.save(img, str(path))

    unscaled, _, _, meta_u = load_nifti_safe(path, native_dtype=True, apply_scaling=False)
    assert unscaled.dtype == np.int16
    assert meta_u["scaled"] is False
    assert np.array_equal(unscaled, raw)

    scaled, _, _, meta_s = load_nifti_safe(path, native_dtype=True, apply_scaling=True)
    assert scaled.dtype == np.float32
    assert meta_s["scaled"] is True
    assert np.allclose(scaled, raw.astype(np.float32) * 2.0 - 100.0)

    n2_path = tmp_path / "vol2.nii.gz"
    nib.save(nib.Nifti2Image(raw, np.eye(4)), str(n2_path))
    n2_arr, _, _, n2_meta = load_nifti_safe(n2_path, native_dtype=True)
    assert n2_meta["header_version"] == 2
    assert n2_arr.dtype == np.int16
    assert np.array_equal(n2_arr, raw)


@requires_nibabel
def test_affine_oblique_and_ras_checks(tmp_path: Path):
    import nibabel as nib

    arr = np.zeros((4, 4, 4), dtype=np.int16)
    theta = np.deg2rad(15.0)
    oblique = np.array([
        [np.cos(theta), -np.sin(theta), 0.0, 0.0],
        [np.sin(theta), np.cos(theta), 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    ob_path = tmp_path / "oblique.nii.gz"
    nib.save(nib.Nifti1Image(arr, oblique), str(ob_path))
    _, _, _, meta = load_nifti_safe(ob_path, require_ras_orthonormal=False)
    assert meta["is_oblique"] is True
    assert meta["is_ras_orthonormal"] is False
    with pytest.raises(ValueError, match="orthonormal RAS"):
        load_nifti_safe(ob_path, require_ras_orthonormal=True)

    flipped = np.diag([-1.0, 1.0, 1.0, 1.0])
    fl_path = tmp_path / "flipped.nii.gz"
    nib.save(nib.Nifti1Image(arr, flipped), str(fl_path))
    _, _, _, fl_meta = load_nifti_safe(fl_path, require_ras_orthonormal=False)
    assert fl_meta["is_oblique"] is False
    assert fl_meta["is_ras_orthonormal"] is False
    with pytest.raises(ValueError, match="orthonormal RAS"):
        load_nifti_safe(fl_path, require_ras_orthonormal=True)

    singular = np.diag([1.0, 1.0, 0.0, 1.0])
    sg_path = tmp_path / "singular.nii"
    sg_path.write_bytes(_build_nifti1_header((4, 4, 4), affine=singular) + arr.tobytes())
    with pytest.raises(ValueError, match="singular affine"):
        load_nifti_safe(sg_path)


@requires_nibabel
def test_multimember_gzip_nifti_supported(tmp_path: Path):
    import nibabel as nib

    arr = np.arange(8, dtype=np.int16).reshape(2, 2, 2)
    raw = nib.Nifti1Image(arr, np.eye(4)).to_bytes()
    split = 180
    path = tmp_path / "multi.nii.gz"
    path.write_bytes(gzip.compress(raw[:split]) + gzip.compress(raw[split:]))
    loaded, _, _, meta = load_nifti_safe(path)
    assert meta["is_gzip"] is True
    assert np.array_equal(loaded, arr)


@requires_nibabel
def test_rrg_medgemma_and_rrg_volume_use_nifti_safe(tmp_path: Path, monkeypatch):
    import nibabel as nib

    # Real end-to-end test for rrg_medgemma.phase_images with LPS->RAS reorientation
    arr = np.linspace(-1000, 1000, 4 * 5 * 6, dtype=np.int16).reshape(4, 5, 6)
    affine = np.diag([-1.0, -1.0, 2.0, 1.0])
    ct_path = tmp_path / "ct_lps.nii.gz"
    nib.save(nib.Nifti1Image(arr, affine), str(ct_path))

    images, info = rrg_medgemma.phase_images(ct_path, 3)
    assert len(images) == 3
    assert info["canonical_shape_xyz"] == [4, 5, 6]
    assert np.allclose(np.diag(info["canonical_affine"])[:3], [1.0, 1.0, 2.0])
    assert [v["canonical_z"] for v in info["views"]] == [0, 2, 5]

    # Bomb rejected through rrg_medgemma and rrg_volume
    bomb = tmp_path / "ct_bomb.nii.gz"
    _write_gzip_bomb(bomb, _build_nifti1_header((512, 512, 226)), 512 * 512 * 226 * 2)
    with pytest.raises(ValueError, match="voxel count|max_bytes|exceeds"):
        rrg_medgemma.phase_images(bomb, 2)

    # Lightweight torch stub exercises rrg_volume.read_volume's safe loader & writeable copy path.
    fake_torch = types.ModuleType("torch")
    fake_nn = types.ModuleType("torch.nn")
    fake_fn = types.ModuleType("torch.nn.functional")

    class _ArrTensor:
        def __init__(self, data):
            self.data = np.asarray(data)

        def __getitem__(self, item):
            return _ArrTensor(self.data[item])

        @property
        def shape(self):
            return self.data.shape

    fake_torch.from_numpy = lambda x: _ArrTensor(x)
    fake_fn.interpolate = lambda t, size, mode, align_corners: _ArrTensor(
        np.zeros((1, 1, *size), dtype=np.float32)
    )
    fake_nn.functional = fake_fn
    fake_torch.nn = fake_nn
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_fn)

    with pytest.raises(ValueError, match="voxel count|max_bytes|exceeds"):
        rrg_volume.read_volume(bomb, shape=(4, 4, 4))

    result, geom = rrg_volume.read_volume(ct_path, shape=(4, 4, 4))
    assert result.shape == (1, 4, 4, 4)
    assert geom["native_shape_xyz"] == [4, 5, 6]
    assert geom["canonical_shape_xyz"] == [4, 5, 6]


@requires_nibabel
def test_canonical_unscaled_preserves_native_dtype_on_non_ras_scaled_volumes(tmp_path: Path):
    import nibabel as nib

    raw = np.array([[[10, 20], [30, 40]], [[50, 60], [70, 80]]], dtype=np.int16)
    lps = np.diag([-1.0, -1.0, 1.0, 1.0])
    for cls, name in ((nib.Nifti1Image, "lps_scaled_n1.nii"), (nib.Nifti2Image, "lps_scaled_n2.nii.gz")):
        path = tmp_path / name
        img = cls(raw, lps)
        img.header.set_slope_inter(2.0, -1000.0)
        img.to_filename(path)

        arr, hdr, aff, meta = load_nifti_safe(path, canonical=True, apply_scaling=False, native_dtype=True)
        assert arr.dtype == np.int16
        assert int(arr.min()) == 10 and int(arr.max()) == 80
        assert meta["scaled"] is False
        assert meta["slope"] == pytest.approx(2.0)
        assert meta["inter"] == pytest.approx(-1000.0)
        assert hdr.get_slope_inter() == (None, None)
        assert np.allclose(aff[:3, :3], np.eye(3))
        assert np.allclose(aff[:3, 3], [-1.0, -1.0, 0.0])
        assert np.allclose(aff @ np.array([0.0, 0.0, 0.0, 1.0]), lps @ np.array([1.0, 1.0, 0.0, 1.0]))
        assert int(arr[0, 0, 0]) == int(raw[1, 1, 0]) == 70

        arr_f32, _, _, meta_f32 = load_nifti_safe(
            path, canonical=True, apply_scaling=False, as_dtype=np.float32
        )
        assert arr_f32.dtype == np.float32
        assert float(arr_f32.min()) == 10.0 and float(arr_f32.max()) == 80.0
        assert meta_f32["scaled"] is False

        arr_f64, _, _, meta_f64 = load_nifti_safe(
            path, canonical=True, apply_scaling=False, native_dtype=False
        )
        assert arr_f64.dtype == np.float64
        assert float(arr_f64.min()) == 10.0 and float(arr_f64.max()) == 80.0
        assert meta_f64["scaled"] is False

        arr_scaled, _, _, meta_scaled = load_nifti_safe(
            path, canonical=True, apply_scaling=True, native_dtype=True
        )
        assert arr_scaled.dtype == np.float32
        assert float(arr_scaled.min()) == pytest.approx(-980.0)
        assert float(arr_scaled.max()) == pytest.approx(-840.0)
        assert meta_scaled["scaled"] is True


def test_gzip_trailing_zeros_early_abort_with_require_exact_size(tmp_path: Path, monkeypatch):
    hdr = _build_nifti1_header((2, 2, 2), datatype=4, bitpix=16)
    exact_payload = hdr + b"\x00" * (2 * 2 * 2 * 2)  # 368 bytes
    exact_path = tmp_path / "exact.nii.gz"
    with gzip.open(exact_path, "wb", compresslevel=9) as fh:
        fh.write(exact_payload)

    bloated = tmp_path / "trailing_50m.nii.gz"
    _write_gzip_bomb(bloated, exact_payload, 50 * 1024 * 1024)

    real_decompressobj = zlib.decompressobj
    seen = {"bytes_out": 0}

    class _CountingDecompressor:
        def __init__(self, *args, **kwargs):
            self._inner = real_decompressobj(*args, **kwargs)

        def decompress(self, data, max_length=0):
            out = self._inner.decompress(data, max_length)
            seen["bytes_out"] += len(out)
            return out

        def flush(self):
            out = self._inner.flush()
            seen["bytes_out"] += len(out)
            return out

        @property
        def unconsumed_tail(self):
            return self._inner.unconsumed_tail

        @property
        def unused_data(self):
            return self._inner.unused_data

        @property
        def eof(self):
            return self._inner.eof

    monkeypatch.setattr(zlib, "decompressobj", _CountingDecompressor)
    with pytest.raises(ValueError, match="NIfTI payload length mismatch"):
        load_nifti_safe(bloated, require_exact_size=True)
    # Must stop immediately once header is parsed rather than decompressing 50 MiB.
    assert seen["bytes_out"] <= 1024

    if HAS_NIBABEL:
        arr, _, _, meta = load_nifti_safe(exact_path, require_exact_size=True)
        assert arr.shape == (2, 2, 2)
        assert meta["decompressed_bytes"] == len(exact_payload)
