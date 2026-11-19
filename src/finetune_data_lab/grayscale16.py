"""Explicit full-range display of native 16-bit gray PNG, without overlays.

This is a numeric display transform, not a clinical window or a DICOM reader.
Source and display identities remain distinct; RGB saturation is never used to
identify the native image. GRAZ authors normalized source PNGs to 0..65535.
"""
from __future__ import annotations

import hashlib
import io
import struct

import numpy as np
from PIL import Image, ImageFile

from .quality import _IMAGE_DECODE_LOCK, inspect_image_bytes

NATIVE_VERSION = "png-u16be-gray-v1"
DISPLAY_VERSION = "png-u16-fullrange-round-1"
DISPLAY_RULE = {"version": DISPLAY_VERSION, "input_range": [0, 65535],
    "output_range": [0, 255], "formula": "floor((uint32(pixel)*255+32767)/65535)",
    "inversion": False, "autocontrast": False, "resize": False, "overlays": False}


def native_png16(raw: bytes) -> tuple[np.ndarray, dict]:
    if (len(raw) < 33 or raw[:8] != b"\x89PNG\r\n\x1a\n" or raw[8:16] != b"\0\0\0\rIHDR"
            or raw[24:26] != bytes([16, 0])):
        raise ValueError("Require a native 16-bit grayscale PNG without alpha")
    width, height = struct.unpack(">II", raw[16:24])
    if not width or not height or width * height > 40_000_000:
        raise ValueError("Unsupported native image dimensions")
    with _IMAGE_DECODE_LOCK:
        previous = ImageFile.LOAD_TRUNCATED_IMAGES
        ImageFile.LOAD_TRUNCATED_IMAGES = False
        try:
            with Image.open(io.BytesIO(raw)) as image:
                image.verify()
            with Image.open(io.BytesIO(raw)) as image:
                image.load()
                if (image.size != (width, height) or getattr(image, "n_frames", 1) != 1
                        or image.getexif().get(274, 1) != 1):
                    raise ValueError("Unsupported frames/orientation or PNG size mismatch")
                if any(key in image.info for key in ("gamma", "srgb", "icc_profile", "transparency")):
                    raise ValueError("Unspecified color/transfer metadata requires a separate display rule")
                pixels = np.asarray(image)
                if pixels.shape != (height, width) or pixels.dtype.kind not in "iu":
                    raise ValueError("Unsupported native grayscale decoding")
                if pixels.min() < 0 or pixels.max() > 65535:
                    raise ValueError("Native grayscale values outside uint16")
                pixels = pixels.astype(np.uint16, copy=True)
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES = previous
    header = f"{NATIVE_VERSION}\0{width}\0{height}\0".encode("ascii")
    native_sha = hashlib.sha256(header + pixels.astype(">u2").tobytes(order="C")).hexdigest()
    return pixels, {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
        "width": width, "height": height, "png_bit_depth": 16, "png_color_type": 0,
        "min_value": int(pixels.min()), "max_value": int(pixels.max()),
        "native_pixel_sha256": native_sha, "native_pixel_digest_version": NATIVE_VERSION}


def render_png16(raw: bytes) -> tuple[bytes, dict]:
    pixels, original = native_png16(raw)
    # uint32 prevents multiplication overflow; positive half-up rounding is fixed.
    display = ((pixels.astype(np.uint32) * 255 + 32767) // 65535).astype(np.uint8)
    stream = io.BytesIO()
    Image.fromarray(display).save(stream, format="PNG", optimize=False, compress_level=6)
    payload = stream.getvalue()
    integrity = inspect_image_bytes(payload)
    return payload, {"rule": DISPLAY_RULE, "original": original, "display": integrity,
        "lossless": False, "quantization_max_source_units": 128.5,
        "image_coordinates_preserved": True, "medical_display_validated": False}
