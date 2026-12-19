"""Synthetic unit and CLI tests for PR-D3 hygiene, stratified split, mixing, and profiling."""
from __future__ import annotations

import hashlib
import io
import json
import math
import struct
import warnings
import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFile

import test_quality_export as fixtures
from finetune_data_lab.cli import main
from finetune_data_lab.export import export_dataset
from finetune_data_lab.hygiene import (
    _scan_xmp_names,
    _shingle_hashes,
    _simhash64,
    audit_image_hygiene,
    near_duplicate_qa,
    normalize_text_v2,
    strip_image_metadata,
)
from finetune_data_lab.mixing import mix_sources
from finetune_data_lab.models import EvidenceRecord, ImageRef
from finetune_data_lab.profiling import (
    HEURISTIC_TOKEN_METHOD,
    _iter_profile_rows,
    estimate_tokens_heuristic,
    profile_package,
)
from finetune_data_lab.quality import group_and_split
from finetune_data_lab.rrg import file_sha, jsonl
from finetune_data_lab.storage import write_json

record_factory = fixtures.record_factory


# ---------------------------------------------------------------------------
# Binary fixture builders (100% synthetic, stdlib + Pillow only)
# ---------------------------------------------------------------------------

def _textured_rgb(width: int = 80, height: int = 80, seed: int = 7) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _inject_png_chunks(png_bytes: bytes, chunks: list[tuple[bytes, bytes]]) -> bytes:
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    pos = 8
    out = bytearray(png_bytes[:8])
    inserted = False
    while pos < len(png_bytes):
        length = struct.unpack_from(">I", png_bytes, pos)[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        raw_chunk = png_bytes[pos : pos + 12 + length]
        if ctype == b"IEND" and not inserted:
            for extra_type, extra_data in chunks:
                out.extend(_png_chunk(extra_type, extra_data))
            inserted = True
        out.extend(raw_chunk)
        pos += 12 + length
    assert inserted
    return bytes(out)


def _inject_jpeg_segments(jpeg_bytes: bytes, segments: list[tuple[int, bytes]]) -> bytes:
    assert jpeg_bytes.startswith(b"\xff\xd8")
    out = bytearray(jpeg_bytes[:2])
    for marker, payload in segments:
        out.extend(bytes([0xFF, marker]))
        out.extend(struct.pack(">H", len(payload) + 2))
        out.extend(payload)
    out.extend(jpeg_bytes[2:])
    return bytes(out)


def _build_tiff_exif(
    endian: str,
    *,
    artist_secret: str | None = None,
    orientation: int | None = None,
    include_sub_ifds: bool = False,
    cycle: bool = False,
) -> bytes:
    byte_order = b"II" if endian == "<" else b"MM"
    entries: list[tuple[int, int, int, bytes]] = []
    extra = bytearray()

    def ifd_size(n: int) -> int:
        return 2 + n * 12 + 4

    n_entries = int(artist_secret is not None) + int(orientation is not None) + (3 if include_sub_ifds else 0)
    ifd0_offset = 8
    payload_offset = ifd0_offset + ifd_size(n_entries)

    if artist_secret is not None:
        raw_artist = artist_secret.encode("ascii") + b"\x00"
        if len(raw_artist) <= 4:
            val = raw_artist.ljust(4, b"\x00")
        else:
            val = struct.pack(f"{endian}I", payload_offset + len(extra))
            extra.extend(raw_artist)
            if len(extra) % 2:
                extra.append(0)
        entries.append((0x013B, 2, len(raw_artist), val))  # Artist (ASCII)

    if orientation is not None:
        if endian == "<":
            val = struct.pack("<HH", orientation, 0)
        else:
            val = struct.pack(">HH", orientation, 0)
        entries.append((0x0112, 3, 1, val))  # Orientation (SHORT)

    sub_tables = bytearray()
    if include_sub_ifds:
        exif_ifd_off = payload_offset + len(extra)
        # ExifIFD with DateTimeOriginal (0x9003) ASCII pointing past GPS/Interop
        gps_ifd_off = exif_ifd_off + ifd_size(1)
        interop_ifd_off = gps_ifd_off + ifd_size(1)
        date_off = interop_ifd_off + ifd_size(1)
        date_bytes = b"2025:01:02 03:04:05\x00"

        exif_ifd = bytearray(struct.pack(f"{endian}H", 1))
        exif_ifd.extend(struct.pack(f"{endian}HHI4s", 0x9003, 2, len(date_bytes), struct.pack(f"{endian}I", date_off)))
        exif_ifd.extend(struct.pack(f"{endian}I", 0))

        # GPSInfo with GPSLatitudeRef (0x0001)
        gps_ifd = bytearray(struct.pack(f"{endian}H", 1))
        gps_ifd.extend(struct.pack(f"{endian}HHI4s", 0x0001, 2, 2, b"N\x00\x00\x00"))
        gps_ifd.extend(struct.pack(f"{endian}I", 0))

        # InteropIFD with InteroperabilityIndex (0x0001)
        interop_ifd = bytearray(struct.pack(f"{endian}H", 1))
        interop_ifd.extend(struct.pack(f"{endian}HHI4s", 0x0001, 2, 4, b"R98\x00"))
        interop_ifd.extend(struct.pack(f"{endian}I", 0))

        sub_tables.extend(exif_ifd)
        sub_tables.extend(gps_ifd)
        sub_tables.extend(interop_ifd)
        sub_tables.extend(date_bytes)

        entries.append((0x8769, 4, 1, struct.pack(f"{endian}I", exif_ifd_off)))
        entries.append((0x8825, 4, 1, struct.pack(f"{endian}I", gps_ifd_off)))
        entries.append((0xA005, 4, 1, struct.pack(f"{endian}I", interop_ifd_off)))

    header = byte_order + struct.pack(f"{endian}HI", 42, ifd0_offset)
    ifd0 = bytearray(struct.pack(f"{endian}H", len(entries)))
    for tag, ftype, count, val in entries:
        ifd0.extend(struct.pack(f"{endian}HHI4s", tag, ftype, count, val))
    ifd0.extend(struct.pack(f"{endian}I", ifd0_offset if cycle else 0))
    return header + bytes(ifd0) + bytes(extra) + bytes(sub_tables)


def _build_app13_iptc(secret: str) -> bytes:
    def dataset(rec: int, ds: int, data: bytes) -> bytes:
        return bytes([0x1C, rec, ds]) + struct.pack(">H", len(data)) + data

    iptc = bytearray()
    iptc.extend(dataset(2, 80, secret.encode("ascii")))  # Byline
    # Extended dataset length (> 32767? test small extended header length=2)
    ext_payload = (secret + "_EXT").encode("ascii")
    iptc.extend(bytes([0x1C, 2, 120]) + struct.pack(">H", 0x8002) + struct.pack(">H", len(ext_payload)) + ext_payload)
    # 8BIM resource block 0x0404 with empty Pascal name (1 byte len=0, padded to 2 bytes)
    block = b"8BIM" + struct.pack(">H", 0x0404) + b"\x00\x00" + struct.pack(">I", len(iptc)) + bytes(iptc)
    if len(iptc) % 2:
        block += b"\x00"
    return b"Photoshop 3.0\x00" + block


def _encode(img: Image.Image, fmt: str) -> bytes:
    buf = io.BytesIO()
    if fmt == "JPEG":
        img.save(buf, format="JPEG", quality=92)
    else:
        img.save(buf, format=fmt)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Feature 18: Text normalization & QA near-duplicate checks
# ---------------------------------------------------------------------------

def test_normalize_text_v2_disjoint_controls_nfc_and_zero_leak():
    canary = "CANARY_RAW_WORD"
    raw = (
        f"e\u0301\u200b\u200d\u2060\ufeff"  # NFC e+acute + 4 zero-width
        f"\u202a\u202e\u2066\u2069"         # 4 BiDi controls
        f"\x00\x07\x0b\x0c\x1c\x85\x7f\x90" # 4 removed + 4 space-replaced illegal controls
        f"\t\n  {canary}  "
    )
    normalized, receipt = normalize_text_v2(raw)
    assert normalized == f"é {canary}"
    assert receipt["zero_width_count"] == 4
    assert receipt["bidi_control_count"] == 4
    assert receipt["control_replaced_with_space_count"] == 4
    assert receipt["control_removed_count"] == 4
    assert receipt["control_char_count"] == 8
    assert receipt["nfc_changed"] is True
    assert receipt["whitespace_changed"] is True
    assert receipt["changed"] is True
    # Only U+XXXX hex keys allowed; zero raw text or characters in receipt.
    assert all(key.startswith("U+") and len(key) >= 6 for key in receipt["codepoint_counts"])
    assert canary not in json.dumps(receipt)
    assert "é" not in json.dumps(receipt)
    assert "\u200b" not in json.dumps(receipt)
    with pytest.raises(TypeError):
        normalize_text_v2(123)  # type: ignore[arg-type]


def test_near_duplicate_qa_exact_recall_simhash_and_template_collapse():
    canary = "SECRET_PATIENT_TEXT_42"
    pairs = [
        (f"Is there a lesion in region 12 for {canary}?", "Yes, focal lucency visible."),
        (f"  is there\u200b a lesion in region 12 for {canary}? ", "Yes, focal lucency visible."),
        (f"Is there a lesion in region 13 for {canary}?", "Yes, focal lucency visible."),
        (f"Is there a lesion in region 99 for {canary}?", "Yes, focal lucency visible."),
        ("Completely unrelated anatomical query?", "No abnormality detected."),
        ("", ""),
        ("", ""),
        ("Hi", "No"),
        ("Hi", "No"),
    ]
    report = near_duplicate_qa(pairs, jaccard_threshold=0.75, shingle_size=5, simhash_max_distance=10, template_prefix_chars=18)

    # Brute-force oracle for Jaccard >= 0.75 across unique normalized pairs.
    norm_keys = []
    for q, a in pairs:
        nq, _ = normalize_text_v2(q)
        na, _ = normalize_text_v2(a)
        norm_keys.append((nq.casefold(), na.casefold()))
    unique = list(dict.fromkeys(norm_keys))
    shingles = [set(_shingle_hashes(" ".join(p for p in k if p), 5)) for k in unique]
    bf_cross_pairs = 0
    for i in range(len(unique)):
        for j in range(i + 1, len(unique)):
            if not shingles[i] and not shingles[j]:
                continue
            inter = len(shingles[i] & shingles[j])
            union = len(shingles[i] | shingles[j])
            if union and inter / union >= 0.75 - 1e-12:
                bf_cross_pairs += norm_keys.count(unique[i]) * norm_keys.count(unique[j])

    assert report["total_pairs"] == len(pairs)
    assert report["exact_duplicate_pairs"] == 3  # 1 canary + 1 empty + 1 short
    assert report["near_duplicate_cross_exact_pairs"] == bf_cross_pairs
    assert report["template_collapse"]["distinct_question_skeletons"] < report["template_collapse"]["distinct_question_prefixes"] + 4
    assert report["template_collapse"]["max_question_skeleton_rows"] == 4
    assert canary not in json.dumps(report)

    # Brute-force oracle for SimHash <= 10 and <= 20 (non-banded path).
    fps = [_simhash64(tuple(sorted(s))) for s in shingles]
    for max_dist in (10, 20):
        sh_report = near_duplicate_qa(pairs, jaccard_threshold=0.85, shingle_size=5, simhash_max_distance=max_dist)
        bf_sh_pairs = 0
        for i, key_i in enumerate(unique):
            if not shingles[i]:
                continue
            ci = norm_keys.count(key_i)
            bf_sh_pairs += ci * (ci - 1) // 2
            for j in range(i + 1, len(unique)):
                if not shingles[j]:
                    continue
                if (fps[i] ^ fps[j]).bit_count() <= max_dist:
                    bf_sh_pairs += ci * norm_keys.count(unique[j])
        assert sh_report["simhash"]["near_duplicate_pairs"] == bf_sh_pairs

    # Determinism & empty input.
    assert report == near_duplicate_qa(pairs, jaccard_threshold=0.75, shingle_size=5, simhash_max_distance=10, template_prefix_chars=18)
    empty = near_duplicate_qa([])
    assert empty["total_pairs"] == 0 and empty["cluster_count"] == 0 and empty["simhash"] is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"jaccard_threshold": True},
        {"jaccard_threshold": float("nan")},
        {"jaccard_threshold": 0.0},
        {"jaccard_threshold": 1.1},
        {"shingle_size": 0},
        {"shingle_size": True},
        {"simhash_max_distance": -1},
        {"simhash_max_distance": 65},
        {"simhash_max_distance": False},
        {"template_prefix_chars": 0},
    ],
)
def test_near_duplicate_qa_rejects_invalid_args(kwargs):
    with pytest.raises(ValueError):
        near_duplicate_qa([("a", "b")], **kwargs)


# ---------------------------------------------------------------------------
# Feature 18: Image hygiene audit & metadata stripping
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("endian", ["<", ">"])
def test_jpeg_audit_exif_xmp_iptc_com_and_strip_zero_leaks(endian):
    exif_secret = "CANARY_EXIF_ARTIST_991"
    xmp_secret = "CANARY_XMP_CREATOR_992"
    iptc_secret = "CANARY_IPTC_BYLINE_993"
    com_secret = "CANARY_COM_NOTE_994"

    base = _encode(_textured_rgb(80, 64), "JPEG")
    tiff = _build_tiff_exif(endian, artist_secret=exif_secret, include_sub_ifds=True)
    xmp_xml = (
        f'<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        f'<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        f'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        f'<rdf:Description rdf:about="" dc:creator="{xmp_secret}">'
        f'<dc:title>{xmp_secret}</dc:title></rdf:Description></rdf:RDF></x:xmpmeta>'
    ).encode("utf-8")
    xmp_ext = b"http://ns.adobe.com/xmp/extension/\x00" + b"0" * 32 + struct.pack(">II", 10, 0) + b"<x/>"
    raw = _inject_jpeg_segments(
        base,
        [
            (0xE1, b"Exif\x00\x00" + tiff),
            (0xE1, b"http://ns.adobe.com/xap/1.0/\x00" + xmp_xml),
            (0xE1, xmp_ext),
            (0xED, _build_app13_iptc(iptc_secret)),
            (0xFE, com_secret.encode("ascii")),
        ],
    )
    snapshot = bytes(raw)
    audit = audit_image_hygiene(raw)
    serialized = json.dumps(audit)
    for secret in (exif_secret, xmp_secret, iptc_secret, com_secret):
        assert secret not in serialized

    assert audit["has_metadata"] is True
    assert set(["exif", "xmp", "iptc", "com"]).issubset(audit["categories"])
    assert "Artist" in audit["exif"]["tag_names"]
    assert "DateTimeOriginal" in audit["exif"]["tag_names"]
    assert "GPSLatitudeRef" in audit["exif"]["tag_names"]
    assert "InteropIndex" in audit["exif"]["tag_names"]
    assert audit["exif"]["parse_status"] == "parsed"
    assert "creator" in audit["xmp"]["attribute_names"]
    assert "title" in audit["xmp"]["element_names"]
    assert audit["xmp"]["has_dtd_or_entity"] is False
    assert audit["xmp"]["has_extension"] is True
    assert "2:80(Byline)" in audit["iptc"]["tag_ids"]
    assert "2:120(CaptionAbstract)" in audit["iptc"]["tag_ids"]
    assert audit["com"]["count"] == 1 and audit["com"]["bytes"] == len(com_secret)

    # Strip metadata and confirm clean re-audit + untouched input bytes.
    clean, receipt = strip_image_metadata(raw)
    assert raw == snapshot
    after = audit_image_hygiene(clean)
    assert after["has_metadata"] is False
    assert receipt["remaining_metadata_chunks"] == 0
    assert receipt["stripped_chunks"] == audit["metadata_chunks"]
    assert receipt["original_sha256"] == hashlib.sha256(snapshot).hexdigest()
    assert receipt["clean_sha256"] == hashlib.sha256(clean).hexdigest()


def test_jpeg_xmp_dtd_flag_and_exif_cycle_guard():
    base = _encode(_textured_rgb(64, 64), "JPEG")
    dtd_xmp = b'<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><x:xmpmeta/>'
    cyclic_tiff = _build_tiff_exif("<", artist_secret="SAFE_TEST", cycle=True)
    raw = _inject_jpeg_segments(
        base,
        [
            (0xE1, b"Exif\x00\x00" + cyclic_tiff),
            (0xE1, b"http://ns.adobe.com/xap/1.0/\x00" + dtd_xmp),
        ],
    )
    audit = audit_image_hygiene(raw)
    assert audit["xmp"]["has_dtd_or_entity"] is True
    assert audit["xmp"]["element_names"] == []
    assert "Artist" in audit["exif"]["tag_names"]
    assert "SAFE_TEST" not in json.dumps(audit)


def test_jpeg_exif_orientation_transposed_during_strip():
    img = Image.new("RGB", (80, 40), (30, 60, 90))
    ImageDraw.Draw(img).rectangle((0, 0, 20, 40), fill=(240, 220, 10))
    base = _encode(img, "JPEG")
    tiff = _build_tiff_exif("<", orientation=6)  # 90° CW -> 40x80
    raw = _inject_jpeg_segments(base, [(0xE1, b"Exif\x00\x00" + tiff)])
    before = audit_image_hygiene(raw)
    assert (before["width"], before["height"]) == (80, 40)
    assert (before["oriented_width"], before["oriented_height"]) == (40, 80)
    assert before["orientation_applied"] is True

    clean, receipt = strip_image_metadata(raw)
    after = audit_image_hygiene(clean)
    assert (after["width"], after["height"]) == (40, 80)
    assert after["orientation_applied"] is False
    assert after["has_metadata"] is False
    assert receipt["orientation_applied"] is True


def test_png_audit_text_itxt_ztxt_exif_and_16bit_strip():
    t_secret = "CANARY_PNG_TEXT_101"
    i_secret = "CANARY_PNG_ITXT_102"
    z_secret = "CANARY_PNG_ZTXT_103"
    e_secret = "CANARY_PNG_EXIF_104"

    # 16-bit grayscale image with distinct high dynamic values.
    arr16 = np.linspace(0, 65000, 64 * 64, dtype=np.uint16).reshape((64, 64))
    base16 = _encode(Image.fromarray(arr16), "PNG")
    raw16 = _inject_png_chunks(
        base16,
        [
            (b"tEXt", b"PatientName\x00" + t_secret.encode("latin-1")),
            (b"iTXt", b"Description\x00\x00\x00en\x00translated\x00" + i_secret.encode("utf-8")),
            (b"zTXt", b"Comment\x00\x00" + zlib.compress(z_secret.encode("latin-1"))),
            (b"tEXt", b"bad\nkeyword\x00" + t_secret.encode("latin-1")),
            (b"eXIf", _build_tiff_exif("<", artist_secret=e_secret)),
        ],
    )
    audit = audit_image_hygiene(raw16)
    serialized = json.dumps(audit)
    for secret in (t_secret, i_secret, z_secret, e_secret, "bad\nkeyword", "translated"):
        assert secret not in serialized
    assert audit["mode"] == "I;16"
    assert audit["bit_depth"] == 16
    assert audit["png_text"]["chunk_counts"] == {"tEXt": 2, "iTXt": 1, "zTXt": 1}
    assert set(audit["png_text"]["keywords"]) == {"PatientName", "Description", "Comment", "<nonstandard_keyword>"}
    assert "Artist" in audit["exif"]["tag_names"]

    # Confirm strip preserves 16-bit grayscale pixels bit-for-bit.
    clean16, receipt = strip_image_metadata(raw16, output_format="PNG")
    after16 = audit_image_hygiene(clean16)
    assert after16["has_metadata"] is False
    assert after16["mode"] == "I;16" and after16["bit_depth"] == 16
    assert receipt["mode"] == "I;16" and receipt["bit_depth"] == 16
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(clean16))), arr16)

    # Incompatible mode -> JPEG must fail closed.
    with pytest.raises(ValueError, match="incompatible"):
        strip_image_metadata(raw16, output_format="JPEG")


def test_png_ztxt_not_decompressed_and_incompatible_modes():
    # Corrupt non-zlib payload inside zTXt must not trigger decompression error in audit.
    base = _encode(_textured_rgb(64, 64), "PNG")
    # Put non-zlib bytes; Pillow itself ignores invalid zTXt during decode while our parser never decompresses it.
    raw = _inject_png_chunks(base, [(b"zTXt", b"CustomNote\x00\x00not-valid-zlib-CANARY_Z")])
    audit = audit_image_hygiene(raw)
    assert audit["png_text"]["chunk_counts"]["zTXt"] == 1
    assert "CustomNote" in audit["png_text"]["keywords"]
    assert "CANARY_Z" not in json.dumps(audit)

    for mode, img in (
        ("RGBA", Image.new("RGBA", (64, 64), (10, 20, 30, 255))),
        ("LA", Image.new("LA", (64, 64), (50, 255))),
        ("P", Image.new("RGB", (64, 64), (10, 90, 200)).convert("P")),
        ("1", Image.new("1", (64, 64), 1)),
    ):
        png = _encode(img, "PNG")
        with pytest.raises(ValueError, match="incompatible"):
            strip_image_metadata(png, output_format="JPEG")
        clean_png, _ = strip_image_metadata(png, output_format="PNG")
        assert audit_image_hygiene(clean_png)["has_metadata"] is False


def test_image_hygiene_quality_flags_and_modes():
    blank = _encode(Image.new("L", (80, 80), 128), "PNG")
    blank_report = audit_image_hygiene(blank)
    assert blank_report["flags"]["low_std"] is True
    assert blank_report["flags"]["extreme_aspect_ratio"] is False
    assert blank_report["flags"]["low_resolution"] is False

    # RGBA with constant RGB but varying alpha must still flag low_std!
    rgba_arr = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba_arr[..., :3] = 100
    rgba_arr[..., 3] = np.arange(64, dtype=np.uint8)[None, :] * 4
    rgba_report = audit_image_hygiene(_encode(Image.fromarray(rgba_arr, mode="RGBA"), "PNG"))
    assert rgba_report["has_alpha"] is True
    assert rgba_report["flags"]["low_std"] is True

    strip_img = _encode(Image.new("RGB", (600, 64), (10, 200, 30)), "PNG")
    strip_report = audit_image_hygiene(strip_img)
    assert strip_report["flags"]["extreme_aspect_ratio"] is True
    assert strip_report["flags"]["low_resolution"] is False

    tiny_report = audit_image_hygiene(_encode(_textured_rgb(32, 48), "PNG"))
    assert tiny_report["flags"]["low_resolution"] is True
    assert tiny_report["flags"]["low_std"] is False

    # 1-bit image metrics
    bw = Image.new("1", (64, 64), 0)
    ImageDraw.Draw(bw).rectangle((0, 0, 32, 64), fill=1)
    bw_report = audit_image_hygiene(_encode(bw, "PNG"))
    assert bw_report["bit_depth"] == 1 and bw_report["flags"]["low_std"] is False


def test_image_hygiene_corrupt_truncated_unsupported_and_bomb_guards():
    valid_jpeg = _encode(_textured_rgb(64, 64), "JPEG")
    valid_png = _encode(_textured_rgb(64, 64), "PNG")
    previous_trunc = ImageFile.LOAD_TRUNCATED_IMAGES
    previous_max = Image.MAX_IMAGE_PIXELS
    try:
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        with pytest.raises(ValueError):
            audit_image_hygiene(valid_jpeg[:10])
        with pytest.raises(ValueError):
            audit_image_hygiene(valid_png[:-12])  # missing IEND
        with pytest.raises(ValueError):
            audit_image_hygiene(b"\xff\xd8NOT_A_MARKER")
        with pytest.raises(ValueError):
            audit_image_hygiene(_encode(_textured_rgb(16, 16), "BMP"))
        with pytest.raises(ValueError):
            audit_image_hygiene(_encode(_textured_rgb(16, 16), "GIF"))
        # Truncated JPEG pixel stream (has SOS header, cut mid-scan) must fail and restore flag.
        with pytest.raises((OSError, ValueError)):
            audit_image_hygiene(valid_jpeg[:-20])
        assert ImageFile.LOAD_TRUNCATED_IMAGES is True

        # Decompression bomb guard triggers even when caller had MAX_IMAGE_PIXELS = None.
        Image.MAX_IMAGE_PIXELS = 100
        with pytest.raises(Image.DecompressionBombError):
            audit_image_hygiene(valid_png)
        assert Image.MAX_IMAGE_PIXELS == 100
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = previous_trunc
        Image.MAX_IMAGE_PIXELS = previous_max


# ---------------------------------------------------------------------------
# Feature 19: Stratified connected-component splitting
# ---------------------------------------------------------------------------

def test_stratified_split_none_parity_and_component_guarantees(record_factory):
    # Pure hash parity when stratify_by=None.
    recs = [record_factory(f"r{i:02d}") for i in range(12)]
    baseline_expected = {}
    for rec in recs:
        comp_id = hashlib.sha256(rec.id.encode()).hexdigest()
        draw = int(hashlib.sha256(f"42:{comp_id}".encode()).hexdigest(), 16) / (1 << 256)
        baseline_expected[rec.id] = (
            "train" if draw < 0.8 else "validation" if draw < 0.9 else "test"
        )
    none_result = group_and_split(recs, seed=42, ratios=(0.8, 0.1, 0.1), stratify_by=None)
    assert {r.id: r.split for r in none_result} == baseline_expected

    # Connected component stays together despite mixed labels inside component (majority vote).
    a = record_factory("comp-a")
    b = record_factory("comp-b", images=a.images)
    c = record_factory("comp-c", images=a.images)
    labels = {"comp-a": "rare", "comp-b": "common", "comp-c": "common"}
    grouped = group_and_split([c, a, b], seed=7, stratify_by=lambda r: labels[r.id])
    grouped_rev = group_and_split([a, b, c], seed=7, stratify_by=lambda r: labels[r.id])
    assert len({r.split for r in grouped}) == 1
    assert len({r.metadata["split_group"] for r in grouped}) == 1
    assert [r.model_dump() for r in grouped] == [r.model_dump() for r in grouped_rev]

    # Official split precedence even with zero ratio, plus conflict quarantine parity.
    locked = record_factory("locked", split="test")
    free_recs = [record_factory(f"f{i}") for i in range(5)]
    zero_split_res = group_and_split(
        [locked, *free_recs],
        ratios=(1.0, 0.0, 0.0),
        stratify_by=lambda r: "only",
    )
    by_id = {r.id: r for r in zero_split_res}
    assert by_id["locked"].split == "test"
    assert all(by_id[f"f{i}"].split == "train" for i in range(5))

    x = record_factory("conflict-x", patient="p1", split="train")
    y = record_factory("conflict-y", patient="p1", split="validation")
    with pytest.raises(ValueError, match="conflicting official splits"):
        group_and_split([x, y], stratify_by=lambda r: "s")
    hash_conflicts: list[dict] = []
    strat_conflicts: list[dict] = []
    assert group_and_split([x, y], conflicts=hash_conflicts) == []
    assert group_and_split([x, y], conflicts=strat_conflicts, stratify_by=lambda r: "s") == []
    assert strat_conflicts == hash_conflicts


def test_stratified_split_improves_minority_class_coverage(record_factory):
    # 10 minority + 90 majority independent records with 80/10/10 ratios.
    recs = [record_factory(f"min-{i:02d}") for i in range(10)] + [
        record_factory(f"maj-{i:02d}") for i in range(90)
    ]
    strat_fn = lambda r: "minority" if r.id.startswith("min-") else "majority"
    stratified = group_and_split(recs, seed=42, ratios=(0.8, 0.1, 0.1), stratify_by=strat_fn)
    min_splits = [r.split for r in stratified if r.id.startswith("min-")]
    assert min_splits.count("train") == 8
    assert min_splits.count("validation") == 1
    assert min_splits.count("test") == 1

    # Compare against pure hash across seeds: stratified guarantees non-zero val/test always.
    pure_zero_val_seeds = 0
    for seed in range(20):
        pure = group_and_split(recs, seed=seed, ratios=(0.8, 0.1, 0.1))
        if sum(1 for r in pure if r.id.startswith("min-") and r.split == "validation") == 0:
            pure_zero_val_seeds += 1
    assert pure_zero_val_seeds > 0


# ---------------------------------------------------------------------------
# Feature 20: Multi-source mixing & resampling
# ---------------------------------------------------------------------------

def test_mixing_weights_temperature_epoch_cycle_and_single_split():
    rows = [
        {"id": f"a-{i}", "source": "src_a", "split": "train", "images": [f"img/a_{i}.png"]}
        for i in range(9)
    ] + [
        {
            "id": f"b-{i}",
            "source": "src_b",
            "split": "train",
            "images": [{"path": f"img/b_{i}.png", "sha256": hashlib.sha256(f"b{i}".encode()).hexdigest()}],
        }
        for i in range(3)
    ]

    # Explicit equal weights over 12 samples -> 6 src_a, 6 src_b (src_b oversampled exactly 2 epochs).
    mixed, receipt = mix_sources(rows, weights={"src_a": 1.0, "src_b": 1.0}, total_samples=12, seed=11)
    assert receipt["version"] == "source-mix-v1"
    assert receipt["mode"] == "weights"
    assert receipt["total_rows"] == 12
    assert receipt["oversampled"] is True
    assert receipt["per_source"]["src_a"]["sampled_count"] == 6
    assert receipt["per_source"]["src_b"]["sampled_count"] == 6
    assert receipt["per_source"]["src_b"]["effective_epochs_per_source"] == 2.0
    assert receipt["per_source"]["src_b"]["raw_unique_images"] == 3
    assert receipt["per_source"]["src_b"]["unique_images"] == 3
    assert receipt["unique_source_images"] == 9  # 6 unique from src_a + 3 from src_b
    # Epoch-cycling check: every src_b row must appear exactly twice.
    b_ids = [r["id"] for r in mixed if r["source"] == "src_b"]
    assert sorted(b_ids.count(f"b-{i}") for i in range(3)) == [2, 2, 2]
    # Zero raw paths or hashes in receipt.
    assert "img/" not in json.dumps(receipt)
    assert hashlib.sha256(b"b0").hexdigest() not in json.dumps(receipt)
    # Deterministic replay.
    assert mix_sources(rows, weights={"src_a": 1.0, "src_b": 1.0}, total_samples=12, seed=11) == (mixed, receipt)

    # Disallow oversampling raises cleanly.
    with pytest.raises(ValueError, match="allow_oversample"):
        mix_sources(rows, weights={"src_a": 1.0, "src_b": 1.0}, total_samples=12, allow_oversample=False)

    # Temperature alpha=0.5 upsamples minority src_b relative to alpha=1.0.
    _, temp_half = mix_sources(rows, temperature=0.5, total_samples=100, seed=5)
    _, temp_one = mix_sources(rows, temperature=1.0, total_samples=100, seed=5)
    assert temp_half["per_source"]["src_b"]["sampled_count"] > temp_one["per_source"]["src_b"]["sampled_count"]
    assert temp_half["total_rows"] == 100 and temp_one["total_rows"] == 100

    # Cross-split, missing split, and invalid options rejected without leaking row data.
    with pytest.raises(ValueError, match="cross-split"):
        mix_sources([*rows, {"id": "leak", "source": "src_a", "split": "test", "images": []}], temperature=1.0)
    with pytest.raises(ValueError, match="cross-split"):
        mix_sources([{"id": "missing", "source": "src_a", "images": []}], temperature=1.0)
    with pytest.raises(ValueError):
        mix_sources(rows, weights={"src_a": 1.0, "src_b": 1.0}, temperature=0.5)
    with pytest.raises(ValueError):
        mix_sources(rows)
    with pytest.raises(ValueError):
        mix_sources(rows, weights={"src_a": 1.0})  # missing src_b
    with pytest.raises(ValueError):
        mix_sources(rows, weights={"src_a": 1.0, "src_b": 1.0, "extra": 1.0})
    with pytest.raises(ValueError):
        mix_sources(rows, temperature=0.0)
    with pytest.raises(ValueError):
        mix_sources(rows, temperature=1.2)
    empty_out, empty_rcpt = mix_sources([], temperature=0.5, total_samples=0)
    assert empty_out == [] and empty_rcpt["total_rows"] == 0
    with pytest.raises(ValueError):
        mix_sources([], temperature=0.5, total_samples=2)


# ---------------------------------------------------------------------------
# Feature 21: Zero-leak profiling & CLI `profile`
# ---------------------------------------------------------------------------

def test_profile_cli_zero_leak_truncation_and_no_hygiene(tmp_path, capsys):
    q_canary = "CANARY_QUESTION_SECRET_77"
    a_canary = "CANARY_ANSWER_SECRET_88"
    e_canary = "CANARY_EVIDENCE_SECRET_99"
    p_canary = "CANARY_PATIENT_SECRET_66"
    m_canary = "CANARY_META_SECRET_55"

    # Build a synthetic PNG carrying a tEXt chunk with secret value and safe keyword.
    img_path = tmp_path / "CANARY_FILENAME_44.png"
    base_png = _encode(_textured_rgb(80, 80, seed=3), "PNG")
    raw_png = _inject_png_chunks(base_png, [(b"tEXt", b"Comment\x00" + m_canary.encode("latin-1"))])
    img_path.write_bytes(raw_png)
    sha = hashlib.sha256(raw_png).hexdigest()

    rec_train = EvidenceRecord(
        id="CANARY_REC_ID_1",
        source="synth_source_a",
        source_id="CANARY_DOC_1",
        url="https://example.invalid/synth",
        license="cc0-1.0",
        evidence=f"{e_canary} focal bright area is present.",
        images=[ImageRef(path=str(img_path), sha256=sha)],
        group_id="CANARY_GROUP_1",
        patient_id=p_canary,
        split="train",
    )
    img2_path = tmp_path / "other.png"
    raw_png2 = _encode(_textured_rgb(80, 80, seed=9), "PNG")
    img2_path.write_bytes(raw_png2)
    rec_val = EvidenceRecord(
        id="CANARY_REC_ID_2",
        source="synth_source_b",
        source_id="CANARY_DOC_2",
        url="https://example.invalid/synth2",
        license="cc0-1.0",
        evidence=f"{e_canary} normal control image.",
        images=[ImageRef(path=str(img2_path), sha256=hashlib.sha256(raw_png2).hexdigest())],
        group_id="CANARY_GROUP_2",
        patient_id="CANARY_PATIENT_2",
        split="validation",
    )
    s1 = fixtures.sample(
        rec_train,
        identifier="s1",
        question=f"中文问题 {q_canary}?",
        answer=f"{a_canary} " * 20,
        evidence_quote="focal bright area is present.",
        labels=["label_alpha", "label_beta"],
    )
    s2 = fixtures.sample(
        rec_val,
        identifier="s2",
        question="Short question?",
        answer="Normal.",
        evidence_quote="normal control image.",
        labels=["label_alpha"],
    )
    pkg = tmp_path / "CANARY_PKG_DIR_33"
    export_dataset([s1, s2], [rec_train, rec_val], pkg, {"target_count": 2, "status": "complete"})
    capsys.readouterr()

    # Heuristic CJK-aware token estimation check.
    assert estimate_tokens_heuristic("中文ab") == 2 + math.ceil(2 / 4)

    code = main([
        "profile",
        str(pkg),
        "--cutoff-len", "160",
        "--tokens-per-image", "64",
        "--near-dup-threshold", "0.85",
    ])
    assert code == 0
    out_raw = capsys.readouterr().out
    report = json.loads(out_raw)

    assert report["version"] == "package-profile-1"
    assert report["total_rows"] == 2
    assert report["distributions"]["splits"]["counts"] == {"train": 1, "validation": 1}
    assert report["distributions"]["splits"]["normalized_entropy"] == pytest.approx(1.0)
    assert report["distributions"]["sources"]["imbalance_ratio"] == pytest.approx(1.0)
    assert report["distributions"]["labels"]["counts"] == {"label_alpha": 2, "label_beta": 1}
    assert report["image_hygiene"]["enabled"] is True
    assert report["image_hygiene"]["unique_images_audited"] == 2
    assert report["image_hygiene"]["metadata_hit_count"] == 1
    assert report["image_hygiene"]["metadata_tag_name_counts"]["png_text_keywords"] == {"Comment": 1}
    assert report["text_lengths"]["is_heuristic"] is True
    assert report["text_lengths"]["method"] == HEURISTIC_TOKEN_METHOD
    assert report["truncation_risk"]["is_heuristic"] is True
    assert report["truncation_risk"]["exceeds_cutoff_count"] == 1
    assert report["truncation_risk"]["by_split"]["train"]["exceeds_cutoff_count"] == 1
    assert report["truncation_risk"]["by_split"]["validation"]["exceeds_cutoff_count"] == 0

    # Zero-leak assertion across stdout: no canary text, filenames, paths, dir names, or hashes.
    for forbidden in (
        q_canary, a_canary, e_canary, p_canary, m_canary,
        "CANARY_FILENAME_44", "CANARY_PKG_DIR_33", "CANARY_REC_ID_1", "CANARY_DOC_1",
        str(tmp_path), sha,
    ):
        assert forbidden not in out_raw

    # --include-image-hygiene explicitly and --no-image-hygiene both work.
    assert main(["profile", str(pkg), "--include-image-hygiene"]) == 0
    assert json.loads(capsys.readouterr().out)["image_hygiene"]["enabled"] is True
    assert main(["profile", str(pkg), "--no-image-hygiene"]) == 0
    no_img = json.loads(capsys.readouterr().out)
    assert no_img["image_hygiene"]["enabled"] is False
    assert no_img["image_hygiene"]["unique_images_audited"] == 0
    assert no_img["image_hygiene"]["unique_2d_images_seen"] == 2

    # Sanitized error path on corrupt package and invalid CLI options.
    next((pkg / "images").iterdir()).write_bytes(b"corrupt-CANARY_ERR")
    capsys.readouterr()
    assert main(["profile", str(pkg)]) == 1
    err_io = capsys.readouterr()
    assert not err_io.out
    assert json.loads(err_io.err)["status"] == "failed"
    for forbidden in ("CANARY_PKG_DIR_33", str(tmp_path), "CANARY_ERR"):
        assert forbidden not in err_io.err

    assert main(["profile", str(pkg), "--cutoff-len", "0"]) == 1
    assert json.loads(capsys.readouterr().err)["status"] == "failed"
    assert main(["profile", str(pkg), "--near-dup-threshold", "nan"]) == 1
    assert json.loads(capsys.readouterr().err)["status"] == "failed"


def test_profile_skips_3d_nifti_volumes(tmp_path):
    root = tmp_path / "rrg-ct-fixture"
    root.mkdir()
    vol = root / "ct_sample.nii.gz"
    vol.write_bytes(b"\x1f\x8b" + b"synthetic-nifti-placeholder")
    row = {
        "split": "train",
        "patient_id": "SYNTH:p1",
        "sample_id": "exam-1",
        "images": [vol.name],
        "findings": "Synthetic finding text.",
        "impression": "Synthetic impression text.",
        "report": "Findings: Synthetic finding text.\nImpression: Synthetic impression text.",
    }
    (root / "train.jsonl").write_text(jsonl([row]))
    summary = {"splits": {"train": 1}}
    write_json(root / "summary.json", summary)
    files = {p.name: file_sha(p) for p in root.iterdir() if p.is_file()}
    write_json(root / "manifest.json", {"version": "bone-rrg-ct-training-research-v1", "files": files})
    write_json(root.with_suffix(".validation.json"), summary | {"manifest_sha256": file_sha(root / "manifest.json")})

    report = profile_package(root)
    assert report["total_rows"] == 1
    assert report["image_hygiene"]["unique_images_audited"] == 0
    assert report["image_hygiene"]["skipped_3d_volumes"] == 1
    assert report["distributions"]["modalities"]["counts"] == {"ct": 1}
    assert "SYNTH:p1" not in json.dumps(report)
    assert vol.name not in json.dumps(report)


# ---------------------------------------------------------------------------
# Iteration 2 regression tests
# ---------------------------------------------------------------------------

def _make_xr_dev_package(root: Path, image_bytes: bytes, *, filename: str = "img.png") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / filename).write_bytes(image_bytes)
    row = {
        "split": "validation",
        "patient_id": "SYNTH:p1",
        "sample_id": "exam-1",
        "images": [filename],
        "findings": "Synthetic finding text.",
        "impression": "Synthetic impression text.",
    }
    (root / "validation.jsonl").write_text(jsonl([row]))
    summary = {"scope": "evaluation_only", "splits": {"train": 0, "validation": 1, "test": 0}}
    write_json(root / "summary.json", summary)
    files = {p.name: file_sha(p) for p in root.iterdir() if p.is_file()}
    write_json(root / "manifest.json", {"version": "bone-xr-public-development-v1", "files": files})
    write_json(root.with_suffix(".validation.json"), summary | {"manifest_sha256": file_sha(root / "manifest.json")})
    return root


def _craft_bomb_png(width: int = 20000, height: int = 20000) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00" * 16)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def test_cli_profile_sanitizes_decompression_bomb_and_parser_errors(tmp_path, monkeypatch, capsys):
    # 1. Un-monkeypatched 20000x20000 PNG decompression bomb inside verified RRG release.
    bomb_pkg = _make_xr_dev_package(tmp_path / "CANARY_BOMB_DIR", _craft_bomb_png())
    capsys.readouterr()
    assert main(["profile", str(bomb_pkg)]) == 1
    bomb_io = capsys.readouterr()
    assert not bomb_io.out
    assert json.loads(bomb_io.err)["status"] == "failed"
    assert "CANARY_BOMB_DIR" not in bomb_io.err and str(tmp_path) not in bomb_io.err

    # 2. QA package under lowered Image.MAX_IMAGE_PIXELS.
    valid_pkg = _make_xr_dev_package(tmp_path / "CANARY_LOW_MAX", _encode(_textured_rgb(64, 64), "PNG"))
    capsys.readouterr()
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    assert main(["profile", str(valid_pkg)]) == 1
    low_io = capsys.readouterr()
    assert not low_io.out
    assert json.loads(low_io.err)["status"] == "failed"
    assert "CANARY_LOW_MAX" not in low_io.err and str(tmp_path) not in low_io.err
    monkeypatch.undo()

    # 3. SyntaxError, struct.error, and zlib.error are sanitized with no __cause__ leak.
    for exc in (
        SyntaxError("header b'XXCANARY' not valid"),
        struct.error("CANARY_STRUCT_ERR"),
        zlib.error("CANARY_ZLIB_ERR"),
    ):
        def _boom(*args, _exc=exc, **kwargs):
            raise _exc

        monkeypatch.setattr("finetune_data_lab.profiling.profile_package", _boom)
        capsys.readouterr()
        assert main(["profile", str(valid_pkg)]) == 1
        err_io = capsys.readouterr()
        assert not err_io.out
        payload = json.loads(err_io.err)
        assert payload["status"] == "failed"
        assert "CANARY" not in err_io.err and str(tmp_path) not in err_io.err


def test_malformed_png_exif_and_corrupt_exif_warning_suppressed(tmp_path, capsys):
    base_png = _encode(_textured_rgb(64, 64), "PNG")
    for bad_payload in (b"II", b"XXCANARY", b"II*\x00\x08\x00\x00\x00\xff\xff\x00\x00\x00\x00\x00\x00"):
        raw = _inject_png_chunks(base_png, [(b"eXIf", bad_payload)])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            audit = audit_image_hygiene(raw)
        assert not [w for w in caught if issubclass(w.category, UserWarning)]
        assert audit["exif"]["parse_status"] == "malformed"
        assert audit["orientation_applied"] is False
        assert "XXCANARY" not in json.dumps(audit)
        if bad_payload in (b"II", b"XXCANARY"):
            with pytest.raises(ValueError, match="Malformed image EXIF metadata") as exc_info:
                strip_image_metadata(raw)
            assert "XXCANARY" not in str(exc_info.value)
            assert exc_info.value.__cause__ is None

    # End-to-end RRG CLI profile handles malformed eXIf cleanly with empty stderr.
    pkg = _make_xr_dev_package(tmp_path / "exif_bad_pkg", _inject_png_chunks(base_png, [(b"eXIf", b"XXCANARY")]))
    capsys.readouterr()
    assert main(["profile", str(pkg)]) == 0
    io_out = capsys.readouterr()
    assert io_out.err == ""
    assert "XXCANARY" not in io_out.out
    assert json.loads(io_out.out)["image_hygiene"]["metadata_hit_count"] == 1


def test_xmp_unquoted_attribute_no_leak_direct_and_cli(tmp_path, capsys):
    xmp_unquoted = b'<rdf:Description a=CANARY_XMP_UNQUOTED=1 badattr=CANARY_EQ=secret ok="VAL"/>'
    els, attrs, has_dtd, trunc, malformed = _scan_xmp_names(xmp_unquoted)
    assert els == {"Description"}
    assert attrs == {"a", "badattr", "ok"}
    assert has_dtd is False and trunc is False and malformed is True

    _, _, _, _, unclosed_malformed = _scan_xmp_names(b'<rdf:Description ok="UNCLOSED_CANARY')
    assert unclosed_malformed is True

    base_jpg = _encode(_textured_rgb(64, 64), "JPEG")
    jpg = _inject_jpeg_segments(
        base_jpg,
        [(0xE1, b"http://ns.adobe.com/xap/1.0/\x00" + b"<rdf:Description a=CANARY_XMP_CLI=1/>")],
    )
    audit = audit_image_hygiene(jpg)
    assert audit["xmp"]["malformed"] is True
    assert "CANARY_XMP_CLI" not in json.dumps(audit)

    pkg = _make_xr_dev_package(tmp_path / "xmp_unquoted_pkg", jpg, filename="sample.jpg")
    capsys.readouterr()
    assert main(["profile", str(pkg)]) == 0
    out_raw = capsys.readouterr().out
    assert "CANARY_XMP_CLI" not in out_raw
    assert json.loads(out_raw)["image_hygiene"]["metadata_tag_name_counts"]["xmp_attributes"] == {"a": 1}


def test_strip_cmyk_jpeg_raises_clean_value_error():
    cmyk_jpg = _encode(Image.new("CMYK", (64, 64), (10, 20, 30, 40)), "JPEG")
    for fmt in (None, "JPEG", "PNG"):
        with pytest.raises(ValueError, match="CMYK"):
            strip_image_metadata(cmyk_jpg, output_format=fmt)


def test_hygiene_hardening_tolerance_app2_tiff_cycle_and_png_trns():
    # Jaccard threshold <= 1e-12 must not match disjoint pairs.
    disjoint = near_duplicate_qa([("alpha beta gamma", "one"), ("zzzzz yyyyy xxxxx", "two")], jaccard_threshold=1e-13)
    assert disjoint["near_duplicate_cross_exact_pairs"] == 0

    # Non-ICC APP2 (MPF\x00) is other_app; real ICC_PROFILE\x00 APP2 is icc.
    base_jpg = _encode(_textured_rgb(64, 64), "JPEG")
    mpf_audit = audit_image_hygiene(_inject_jpeg_segments(base_jpg, [(0xE2, b"MPF\x001234")]))
    assert "other_app" in mpf_audit["categories"] and "icc" not in mpf_audit["categories"]
    icc_audit = audit_image_hygiene(_inject_jpeg_segments(base_jpg, [(0xE2, b"ICC_PROFILE\x00\x01\x01")]))
    assert "icc" in icc_audit["categories"] and "other_app" not in icc_audit["categories"]

    # TIFF next_ifd cycle reports malformed consistently with sub-IFD cycles.
    cyclic_tiff = _build_tiff_exif("<", artist_secret="SAFE_CYCLE", cycle=True)
    cyc_audit = audit_image_hygiene(_inject_jpeg_segments(base_jpg, [(0xE1, b"Exif\x00\x00" + cyclic_tiff)]))
    assert cyc_audit["exif"]["parse_status"] == "malformed"

    # PNG L and RGB with tRNS report has_alpha=True and preserve transparency on strip.
    for mode, color, trns, expected_mode in (
        ("L", 50, 100, "LA"),
        ("RGB", (50, 60, 70), (10, 20, 30), "RGBA"),
    ):
        img = Image.new(mode, (64, 64), color)
        img.paste(trns, (0, 0, 16, 16))
        buf = io.BytesIO()
        img.save(buf, format="PNG", transparency=trns)
        raw_trns = buf.getvalue()
        before = audit_image_hygiene(raw_trns)
        assert before["has_alpha"] is True
        clean, receipt = strip_image_metadata(raw_trns, output_format="PNG")
        assert receipt["mode"] == expected_mode
        assert audit_image_hygiene(clean)["has_alpha"] is True
        cleaned_img = Image.open(io.BytesIO(clean))
        alpha = cleaned_img.getpixel((0, 0))[-1]
        opaque = cleaned_img.getpixel((32, 32))[-1]
        assert alpha == 0 and opaque == 255


def test_mixing_overflow_key_collision_bad_sha_and_huge_total():
    rows = [
        {"id": "1", "source": "a", "split": "train", "images": ["img/1.png"]},
        {"id": "2", "source": "b", "split": "train", "images": ["img/2.png"]},
    ]
    sel, rcpt = mix_sources(rows, weights={"a": 1e308, "b": 1e308}, total_samples=4, seed=42)
    assert len(sel) == 4 and rcpt["total_rows"] == 4
    assert rcpt["per_source"]["a"]["sampled_count"] == 2
    assert rcpt["per_source"]["b"]["sampled_count"] == 2

    twenty_rows = [{"id": str(i), "source": f"s{i:02d}", "split": "train", "images": []} for i in range(20)]
    twenty_weights = {f"s{i:02d}": 1e307 for i in range(20)}
    sel20, rcpt20 = mix_sources(twenty_rows, weights=twenty_weights, total_samples=20, seed=1)
    assert len(sel20) == 20 and rcpt20["total_rows"] == 20
    assert all(info["sampled_count"] == 1 for info in rcpt20["per_source"].values())

    with pytest.raises(ValueError, match="duplicate"):
        mix_sources(rows, weights={"a": 1.0, " a ": 0.0, "b": 1.0}, total_samples=4)

    for bad_sha in ("", 123, "NOT_A_VALID_SHA256", " " + "a" * 64, "a" * 64 + " ", "a" * 63):
        bad_rows = [{"id": "1", "source": "a", "split": "train", "images": [{"path": "x.png", "sha256": bad_sha}]}]
        with pytest.raises(ValueError, match="invalid image reference mapping"):
            mix_sources(bad_rows, temperature=1.0)

    # None sha256 still falls back to path cleanly.
    none_sha_rows = [{"id": "1", "source": "a", "split": "train", "images": [{"path": "x.png", "sha256": None}]}]
    _, ok_rcpt = mix_sources(none_sha_rows, temperature=1.0)
    assert ok_rcpt["unique_source_images"] == 1

    with pytest.raises(ValueError, match="allow_oversample"):
        mix_sources(rows, temperature=1.0, total_samples=10**309, allow_oversample=False)
    with pytest.raises(ValueError, match="too large"):
        mix_sources(rows, temperature=1.0, total_samples=10**309, allow_oversample=True)


def test_profiling_iter_rows_xr_schema_branch(tmp_path):
    root = tmp_path / "xr-v2-fixture"
    root.mkdir()
    row = {
        "split": "train",
        "images": ["img.png"],
        "instruction": "Describe the radiograph.",
        "report": "Findings: Synthetic.\nImpression: Normal.",
        "labels": ["normal"],
        "modality": "radiograph",
    }
    (root / "accepted.jsonl").write_text(jsonl([row]))
    manifest = {"schema_version": "btxrd-xr-rrg-v2", "files": {"img.png": "0" * 64}}
    extracted = list(_iter_profile_rows(root, manifest))
    assert len(extracted) == 1
    split, source, modality, labels, images, question, answer, _ = extracted[0]
    assert split == "train"
    assert source == "btxrd-xr-rrg-v2"
    assert modality == "radiograph"
    assert labels == ["normal"]
    assert images == ["img.png"]
    assert question == "Describe the radiograph."
    assert answer == "Findings: Synthetic.\nImpression: Normal."

