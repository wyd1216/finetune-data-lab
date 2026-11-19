import io
import hashlib

import numpy as np
from PIL import Image, PngImagePlugin
import pytest

from finetune_data_lab.grayscale16 import native_png16, render_png16


def png(array, **kwargs):
    stream = io.BytesIO()
    Image.fromarray(np.asarray(array)).save(stream, format="PNG", **kwargs)
    return stream.getvalue()


def test_fullrange_monotonic_mapping_keeps_endpoints_and_midtones():
    values = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    result, receipt = render_png16(png(values))
    with Image.open(io.BytesIO(result)) as im:
        mapped = np.asarray(im)
        assert im.mode == "L" and im.size == (256, 256)
    assert mapped[0, 0] == 0 and mapped[-1, -1] == 255
    assert mapped[128, 0] == 128 and len(np.unique(mapped)) == 256
    assert np.all(np.diff(mapped.flatten().astype(np.int16)) >= 0)
    assert np.abs(mapped.astype(float) * 257 - values).max() <= 128
    assert receipt["original"]["native_pixel_sha256"] != receipt["display"]["pixel_sha256"]
    assert receipt["rule"]["autocontrast"] is False


def test_low_dynamic_range_does_not_autostretch_or_saturate():
    values = np.array([[1000, 1500], [2000, 3000]], dtype=np.uint16)
    result, receipt = render_png16(png(values))
    with Image.open(io.BytesIO(result)) as image:
        assert np.asarray(image).tolist() == [[4, 6], [8, 12]]
    assert receipt["medical_display_validated"] is False


def test_native_digest_is_not_the_clipped_rgb_identity():
    left = png(np.full((4, 4), 1000, dtype=np.uint16))
    right = png(np.full((4, 4), 2000, dtype=np.uint16))
    with Image.open(io.BytesIO(left)) as a, Image.open(io.BytesIO(right)) as b:
        assert a.convert("RGB").tobytes() == b.convert("RGB").tobytes()
    assert native_png16(left)[1]["native_pixel_sha256"] != native_png16(right)[1]["native_pixel_sha256"]
    a, _ = render_png16(left)
    b, _ = render_png16(right)
    assert a != b


def test_native_identity_ignores_lossless_container_encoding():
    values = np.arange(32, dtype=np.uint16).reshape(4, 8)
    a, b = png(values, compress_level=0), png(values, compress_level=9)
    assert hashlib.sha256(a).digest() != hashlib.sha256(b).digest()
    assert native_png16(a)[1]["native_pixel_sha256"] == native_png16(b)[1]["native_pixel_sha256"]
    assert render_png16(a)[0] == render_png16(b)[0]


@pytest.mark.parametrize("values", [np.zeros((2, 2), dtype=np.uint8),
                                    np.zeros((2, 2, 3), dtype=np.uint8)])
def test_unsupported_depth_or_channels_rejected(values):
    with pytest.raises(ValueError, match="16-bit"):
        native_png16(png(values))


def test_truncated_and_ambiguous_gamma_are_rejected():
    raw = png(np.arange(16, dtype=np.uint16).reshape(4, 4))
    with pytest.raises((ValueError, OSError, SyntaxError)):
        native_png16(raw[:-20])
    info = PngImagePlugin.PngInfo()
    info.add(b"gAMA", (45455).to_bytes(4, "big"))
    with pytest.raises(ValueError, match="transfer"):
        native_png16(png(np.arange(16, dtype=np.uint16).reshape(4, 4), pnginfo=info))
