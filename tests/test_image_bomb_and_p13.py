"""Tests for Pillow 13.0.0 runtime, decompression-bomb enforcement, and PNG16 color-type check."""
from __future__ import annotations

import hashlib
import io
import struct
import zlib

import numpy as np
import PIL
import pytest
from PIL import Image, ImageFile

from finetune_data_lab.models import EvidenceRecord, ImageRef
from finetune_data_lab.package_audit import _pixel_key
from finetune_data_lab.quality import PIXEL_DIGEST_VERSION, inspect_image_bytes, normalize_records


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def _minimal_png(width: int, height: int, *, bit_depth: int = 8, color_type: int = 0) -> bytes:
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
    bytes_per_pixel = channels * (bit_depth // 8)
    raw_scanline = b"\x00" + (b"\x00" * (width * bytes_per_pixel))
    # Build stream incrementally via zlib.compressobj to keep large bombs tiny in RAM.
    compressor = zlib.compressobj(level=9)
    idat_parts = [compressor.compress(raw_scanline) for _ in range(height)]
    idat_parts.append(compressor.flush())
    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", b"".join(idat_parts))
        + _png_chunk(b"IEND", b"")
    )


def _rgb16_like_png(width: int, height: int, *, color_type: int) -> bytes:
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
    sample = struct.pack(">H", 32768) * channels
    raw_rows = b"".join(b"\x00" + sample * width for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 16, color_type, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw_rows))
        + _png_chunk(b"IEND", b"")
    )


def test_pillow_13_active_and_pixel_digest_version_preserved():
    assert PIL.__version__ == "13.0.0"
    assert PIXEL_DIGEST_VERSION == "exif-rgb-v1"


def test_bomb_9500_90m_is_rejected_with_decompression_bomb_error(tmp_path):
    # 9500 * 9500 = 90_250_000 pixels: above Pillow's 89_478_485 warning threshold
    # and below its 2x hard-error threshold (~178.9M). Must still raise.
    bomb_bytes = _minimal_png(9500, 9500, bit_depth=8, color_type=0)
    assert len(bomb_bytes) < 2_000_000
    with pytest.raises(Image.DecompressionBombError):
        inspect_image_bytes(bomb_bytes)

    bomb_path = tmp_path / "bomb.png"
    bomb_path.write_bytes(bomb_bytes)
    sha = hashlib.sha256(bomb_bytes).hexdigest()
    record = EvidenceRecord(
        id="bomb-1",
        source="synthetic",
        source_id="bomb-1",
        url="https://example.test/bomb",
        license="cc-by-4.0",
        evidence="Synthetic bomb check.",
        images=[ImageRef(path=str(bomb_path), sha256=sha)],
        group_id="synthetic:bomb",
    )
    cleaned, rejected = normalize_records([record], "builtin")
    assert cleaned == []
    assert len(rejected) == 1
    assert rejected[0]["stage"] == "normalize"


def test_warning_zone_bomb_raises_without_mutating_truncated_flag(monkeypatch):
    buf = io.BytesIO()
    Image.new("RGB", (40, 40), "white").save(buf, format="PNG")
    raw = buf.getvalue()
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", True)
    with pytest.raises(Image.DecompressionBombError):
        inspect_image_bytes(raw)
    assert ImageFile.LOAD_TRUNCATED_IMAGES is True


@pytest.mark.parametrize("color_type", [2, 4, 6])
def test_package_audit_does_not_misclassify_16bit_color_or_alpha_png_as_gray16(tmp_path, color_type):
    raw = _rgb16_like_png(8, 6, color_type=color_type)
    path = tmp_path / f"img_ct{color_type}.png"
    path.write_bytes(raw)
    pin = hashlib.sha256(raw).hexdigest()
    expected = inspect_image_bytes(raw, pin)["pixel_sha256"]
    assert _pixel_key(path, pin) == expected


def test_package_audit_keeps_native_gray16_path(tmp_path):
    buf = io.BytesIO()
    Image.fromarray(np.full((8, 6), 1024, dtype=np.uint16)).save(buf, format="PNG")
    raw = buf.getvalue()
    path = tmp_path / "gray16.png"
    path.write_bytes(raw)
    pin = hashlib.sha256(raw).hexdigest()
    from finetune_data_lab.grayscale16 import native_png16

    _, info = native_png16(raw)
    assert _pixel_key(path, pin) == info["native_pixel_sha256"]


def test_package_audit_rejects_short_png_header(tmp_path):
    raw = b"\x89PNG\r\n\x1a\nshort"
    path = tmp_path / "short.png"
    path.write_bytes(raw)
    with pytest.raises(OSError):
        _pixel_key(path, hashlib.sha256(raw).hexdigest())
