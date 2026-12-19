"""Opt-in text normalization, QA near-duplicate checks, and image hygiene audits.

All receipts report aggregate counts, sizes, and structural key/tag names only;
raw text, filenames, filesystem paths, and metadata string values are never emitted.
"""
from __future__ import annotations

import hashlib
import io
import math
import re
import struct
import unicodedata
import warnings
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from PIL import ExifTags, Image, ImageFile, ImageOps

from .quality import _IMAGE_DECODE_LOCK

TEXT_HYGIENE_VERSION = "text-hygiene-v2"
NEAR_DUP_VERSION = "qa-near-dup-v1"
IMAGE_HYGIENE_VERSION = "image-hygiene-v1"
STRIP_METADATA_VERSION = "strip-image-metadata-v1"

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_SOI = b"\xff\xd8"
_XMP_PREFIX = b"http://ns.adobe.com/xap/1.0/\x00"
_XMP_EXT_PREFIX = b"http://ns.adobe.com/xmp/extension/\x00"
_EXIF_PREFIX = b"Exif\x00\x00"
_PHOTOSHOP_PREFIX = b"Photoshop 3.0\x00"

_MAX_IMAGE_PIXELS_FALLBACK = 178_956_970
_MAX_SEGMENTS = 4096
_MAX_IFD_ENTRIES = 1024
_MAX_IFDS = 32
_MAX_XMP_BYTES = 4 * 1024 * 1024
_MAX_XMP_TOKENS = 2048
_MAX_IPTC_RECORDS = 1024

_ZERO_WIDTH_CODEPOINTS = frozenset({
    0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2060, 0xFEFF,
})
_BIDI_CONTROL_CODEPOINTS = frozenset({
    0x202A, 0x202B, 0x202C, 0x202D, 0x202E, 0x2066, 0x2067, 0x2068, 0x2069,
})
_SPACE_CONTROL_CODEPOINTS = frozenset({
    0x000B, 0x000C, 0x001C, 0x001D, 0x001E, 0x001F, 0x0085,
})
_REMOVED_CONTROL_CODEPOINTS = frozenset(
    (*range(0x0000, 0x0009), *range(0x000E, 0x001C), 0x007F, *range(0x0080, 0x0085), *range(0x0086, 0x00A0))
)

_SAFE_PNG_KEYWORD = re.compile(r"^[A-Za-z0-9 _.:-]{1,79}$")
_SAFE_XML_LOCAL_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$")
_DTD_OR_ENTITY_RE = re.compile(rb"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_DIGIT_RUN_RE = re.compile(r"\d+")

_KNOWN_IPTC_TAGS = {
    (2, 5): "ObjectName",
    (2, 25): "Keywords",
    (2, 55): "DateCreated",
    (2, 60): "TimeCreated",
    (2, 80): "Byline",
    (2, 85): "BylineTitle",
    (2, 90): "City",
    (2, 95): "ProvinceState",
    (2, 101): "CountryPrimaryLocationName",
    (2, 105): "Headline",
    (2, 110): "Credit",
    (2, 115): "Source",
    (2, 116): "CopyrightNotice",
    (2, 120): "CaptionAbstract",
    (2, 122): "WriterEditor",
}

_JPEG_INCOMPATIBLE_MODES = frozenset({"I;16", "I;16B", "I;16L", "RGBA", "LA", "P", "PA", "1", "CMYK"})
_SUB_IFD_TAGS = {0x8769: "ExifIFD", 0x8825: "GPSInfo", 0xA005: "InteropIFD"}


def _validate_int(value: Any, name: str, *, minimum: int = 0, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} is out of range")
    return value


def _validate_float(
    value: Any,
    name: str,
    *,
    minimum: float = 0.0,
    exclusive_min: bool = False,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if exclusive_min:
        if result <= minimum:
            raise ValueError(f"{name} is out of range")
    elif result < minimum:
        raise ValueError(f"{name} is out of range")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} is out of range")
    return result


def normalize_text_v2(text: str) -> tuple[str, dict[str, Any]]:
    """Strip invisible/BiDi/illegal controls, apply NFC normalization, and collapse whitespace.

    Whitespace-like control separators (VT, FF, FS, GS, RS, US, NEL) are replaced with
    a single ASCII space before collapsing whitespace; all other illegal C0/C1 controls,
    zero-width characters, and BiDi overrides/isolates are removed. Standard tab, LF,
    and CR characters are left for whitespace collapsing.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    codepoint_counts: Counter[int] = Counter()
    zero_width_count = 0
    bidi_control_count = 0
    control_replaced_count = 0
    control_removed_count = 0
    pieces: list[str] = []

    for ch in text:
        cp = ord(ch)
        if cp in _ZERO_WIDTH_CODEPOINTS:
            zero_width_count += 1
            codepoint_counts[cp] += 1
        elif cp in _BIDI_CONTROL_CODEPOINTS:
            bidi_control_count += 1
            codepoint_counts[cp] += 1
        elif cp in _SPACE_CONTROL_CODEPOINTS:
            control_replaced_count += 1
            codepoint_counts[cp] += 1
            pieces.append(" ")
        elif cp in _REMOVED_CONTROL_CODEPOINTS:
            control_removed_count += 1
            codepoint_counts[cp] += 1
        else:
            pieces.append(ch)

    cleaned = "".join(pieces)
    nfc = unicodedata.normalize("NFC", cleaned)
    normalized = " ".join(nfc.split())
    receipt = {
        "version": TEXT_HYGIENE_VERSION,
        "raw_length": len(text),
        "normalized_length": len(normalized),
        "nfc_changed": nfc != cleaned,
        "whitespace_changed": normalized != nfc,
        "changed": normalized != text,
        "zero_width_count": zero_width_count,
        "bidi_control_count": bidi_control_count,
        "control_char_count": control_replaced_count + control_removed_count,
        "control_replaced_with_space_count": control_replaced_count,
        "control_removed_count": control_removed_count,
        "codepoint_counts": {f"U+{cp:04X}": codepoint_counts[cp] for cp in sorted(codepoint_counts)},
    }
    return normalized, receipt


def _shingle_hashes(text: str, shingle_size: int) -> tuple[int, ...]:
    if not text:
        return ()
    if len(text) <= shingle_size:
        shingles = {text}
    else:
        shingles = {text[i : i + shingle_size] for i in range(len(text) - shingle_size + 1)}
    hashes = {
        int.from_bytes(hashlib.blake2b(item.encode("utf-8"), digest_size=8).digest(), "big")
        for item in shingles
    }
    return tuple(sorted(hashes))


def _simhash64(shingle_hashes: Sequence[int]) -> int:
    if not shingle_hashes:
        return 0
    acc = [0] * 64
    for value in shingle_hashes:
        for bit in range(64):
            acc[bit] += 1 if (value >> bit) & 1 else -1
    fingerprint = 0
    for bit, total in enumerate(acc):
        if total > 0:
            fingerprint |= 1 << bit
    return fingerprint


def _cluster_stats(parents: list[int], weights: list[int]) -> tuple[int, int, int, dict[str, int]]:
    totals: Counter[int] = Counter()
    for idx, weight in enumerate(weights):
        root = idx
        while parents[root] != root:
            root = parents[root]
        totals[root] += weight
    if not totals:
        return 0, 0, 0, {}
    sizes = list(totals.values())
    hist = Counter(sizes)
    duplicate_rows = sum(size for size in sizes if size > 1)
    return len(sizes), max(sizes), duplicate_rows, {str(size): hist[size] for size in sorted(hist)}


def _simhash_pair_count(
    fingerprints: list[int],
    counts: list[int],
    non_empty: list[int],
    max_distance: int,
) -> tuple[int, int]:
    """Count row pairs and rows matching Hamming distance <= max_distance exactly."""
    matched_rows: set[int] = set()
    pair_count = 0
    # Intra-exact-group duplicate pairs always have Hamming distance 0.
    for idx in non_empty:
        c = counts[idx]
        if c > 1:
            pair_count += c * (c - 1) // 2
            matched_rows.add(idx)

    if len(non_empty) < 2:
        return pair_count, sum(counts[idx] for idx in matched_rows)

    checked_pairs: set[tuple[int, int]] = set()
    if max_distance <= 15:
        bands = max_distance + 1
        base_width = 64 // bands
        extra = 64 % bands
        ranges: list[tuple[int, int]] = []
        offset = 0
        for band in range(bands):
            width = base_width + (1 if band < extra else 0)
            ranges.append((offset, (1 << width) - 1))
            offset += width
        for shift, mask in ranges:
            buckets: dict[int, list[int]] = defaultdict(list)
            for idx in non_empty:
                buckets[(fingerprints[idx] >> shift) & mask].append(idx)
            for bucket in buckets.values():
                if len(bucket) < 2:
                    continue
                for pos, left in enumerate(bucket):
                    fp_left = fingerprints[left]
                    for right in bucket[pos + 1 :]:
                        pair = (left, right) if left < right else (right, left)
                        if pair in checked_pairs:
                            continue
                        checked_pairs.add(pair)
                        if (fp_left ^ fingerprints[right]).bit_count() <= max_distance:
                            pair_count += counts[left] * counts[right]
                            matched_rows.add(left)
                            matched_rows.add(right)
    else:
        for pos, left in enumerate(non_empty):
            fp_left = fingerprints[left]
            for right in non_empty[pos + 1 :]:
                if (fp_left ^ fingerprints[right]).bit_count() <= max_distance:
                    pair_count += counts[left] * counts[right]
                    matched_rows.add(left)
                    matched_rows.add(right)

    return pair_count, sum(counts[idx] for idx in matched_rows)


def near_duplicate_qa(
    pairs: Iterable[Sequence[str]],
    *,
    jaccard_threshold: float = 0.85,
    shingle_size: int = 5,
    simhash_max_distance: int | None = None,
    template_prefix_chars: int = 24,
) -> dict[str, Any]:
    """Compute exact/near-duplicate QA and template collapse statistics with zero text leakage."""
    threshold = _validate_float(jaccard_threshold, "jaccard_threshold", minimum=0.0, exclusive_min=True, maximum=1.0)
    k = _validate_int(shingle_size, "shingle_size", minimum=1)
    prefix_chars = _validate_int(template_prefix_chars, "template_prefix_chars", minimum=1)
    if simhash_max_distance is not None:
        simhash_max_distance = _validate_int(simhash_max_distance, "simhash_max_distance", minimum=0, maximum=64)

    exact_counts: Counter[tuple[str, str]] = Counter()
    prefix_counts: Counter[str] = Counter()
    skeleton_counts: Counter[str] = Counter()
    total_pairs = 0

    for item in pairs:
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 2:
            raise ValueError("each QA pair must be a 2-element sequence of strings")
        question, answer = item[0], item[1]
        if not isinstance(question, str) or not isinstance(answer, str):
            raise ValueError("QA pair elements must be strings")
        nq, _ = normalize_text_v2(question)
        na, _ = normalize_text_v2(answer)
        q_cf, a_cf = nq.casefold(), na.casefold()
        exact_counts[(q_cf, a_cf)] += 1
        prefix_counts[q_cf[:prefix_chars]] += 1
        skeleton_counts[_DIGIT_RUN_RE.sub("<N>", q_cf)] += 1
        total_pairs += 1

    unique_keys = list(exact_counts.keys())
    unique_count = len(unique_keys)
    counts = [exact_counts[key] for key in unique_keys]
    exact_dup_pairs = sum(c * (c - 1) // 2 for c in counts)
    exact_dup_rows = sum(c for c in counts if c > 1)
    exact_extra_rows = total_pairs - unique_count

    shingles_list = [
        _shingle_hashes(" ".join(part for part in key if part), k)
        for key in unique_keys
    ]
    shingle_sets = [set(item) for item in shingles_list]
    order = sorted(range(unique_count), key=lambda idx: (len(shingles_list[idx]), idx))

    parents = list(range(unique_count))

    def find(node: int) -> int:
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parents[max(ra, rb)] = min(ra, rb)

    # Exact-recall prefix filtering: when ordered globally by BLAKE2b shingle hash,
    # any pair (A, B) with Jaccard(A, B) >= t must share a shingle within the first
    # |A| - ceil(t * |A|) + 1 elements of A AND within the matching prefix of B.
    inverted_index: dict[int, list[int]] = defaultdict(list)
    near_dup_cross_pairs = 0
    tolerance = min(1e-12, threshold * 0.5)

    for idx in order:
        tokens = shingles_list[idx]
        size = len(tokens)
        if size == 0:
            continue
        req = max(1, math.ceil((threshold - tolerance) * size))
        prefix_len = max(1, min(size, size - req + 1))
        candidates: set[int] = set()
        for token in tokens[:prefix_len]:
            if token in inverted_index:
                candidates.update(inverted_index[token])
        my_set = shingle_sets[idx]
        for other in candidates:
            other_size = len(shingles_list[other])
            if other_size < (threshold - tolerance) * size:
                continue
            inter = len(my_set & shingle_sets[other])
            union_size = size + other_size - inter
            if union_size > 0 and inter / union_size >= threshold - tolerance:
                union(idx, other)
                near_dup_cross_pairs += counts[idx] * counts[other]
        for token in tokens[:prefix_len]:
            inverted_index[token].append(idx)

    # Compress all union-find roots before computing cluster statistics.
    for idx in range(unique_count):
        find(idx)

    cluster_count, max_cluster_size, near_dup_rows, cluster_hist = _cluster_stats(parents, counts)
    exact_parents = list(range(unique_count))
    exact_cluster_count, exact_max_cluster_size, _, exact_cluster_hist = _cluster_stats(exact_parents, counts)
    near_dup_extra_rows = total_pairs - cluster_count
    near_dup_total_pairs = exact_dup_pairs + near_dup_cross_pairs

    simhash_result: dict[str, Any] | None = None
    if simhash_max_distance is not None:
        non_empty = [idx for idx in range(unique_count) if shingles_list[idx]]
        fingerprints = [_simhash64(item) for item in shingles_list]
        sh_pairs, sh_rows = _simhash_pair_count(fingerprints, counts, non_empty, simhash_max_distance)
        simhash_result = {
            "max_distance": simhash_max_distance,
            "near_duplicate_pairs": sh_pairs,
            "near_duplicate_rows": sh_rows,
            "near_duplicate_row_rate": (sh_rows / total_pairs) if total_pairs else 0.0,
        }

    distinct_prefixes = len(prefix_counts)
    max_prefix_rows = max(prefix_counts.values()) if prefix_counts else 0
    repeated_prefix_rows = sum(v for v in prefix_counts.values() if v > 1)
    distinct_skeletons = len(skeleton_counts)
    max_skeleton_rows = max(skeleton_counts.values()) if skeleton_counts else 0
    repeated_skeleton_rows = sum(v for v in skeleton_counts.values() if v > 1)

    return {
        "version": NEAR_DUP_VERSION,
        "config": {
            "jaccard_threshold": threshold,
            "shingle_size": k,
            "simhash_max_distance": simhash_max_distance,
            "template_prefix_chars": prefix_chars,
        },
        "total_pairs": total_pairs,
        "unique_exact_pairs": unique_count,
        "exact_duplicate_pairs": exact_dup_pairs,
        "exact_duplicate_rows": exact_dup_rows,
        "exact_duplicate_extra_rows": exact_extra_rows,
        "exact_duplicate_rate": (exact_extra_rows / total_pairs) if total_pairs else 0.0,
        "exact_duplicate_row_rate": (exact_dup_rows / total_pairs) if total_pairs else 0.0,
        "exact_cluster_count": exact_cluster_count,
        "exact_max_cluster_size": exact_max_cluster_size,
        "exact_cluster_size_histogram": exact_cluster_hist,
        "near_duplicate_pairs": near_dup_total_pairs,
        "near_duplicate_cross_exact_pairs": near_dup_cross_pairs,
        "near_duplicate_rows": near_dup_rows,
        "near_duplicate_extra_rows": near_dup_extra_rows,
        "near_duplicate_rate": (near_dup_extra_rows / total_pairs) if total_pairs else 0.0,
        "near_duplicate_row_rate": (near_dup_rows / total_pairs) if total_pairs else 0.0,
        "cluster_count": cluster_count,
        "max_cluster_size": max_cluster_size,
        "cluster_size_histogram": cluster_hist,
        "simhash": simhash_result,
        "template_collapse": {
            "distinct_question_prefixes": distinct_prefixes,
            "repeated_question_prefix_rows": repeated_prefix_rows,
            "max_question_prefix_rows": max_prefix_rows,
            "top_question_prefix_share": (max_prefix_rows / total_pairs) if total_pairs else 0.0,
            "question_prefix_unique_rate": (distinct_prefixes / total_pairs) if total_pairs else 0.0,
            "distinct_question_skeletons": distinct_skeletons,
            "repeated_question_skeleton_rows": repeated_skeleton_rows,
            "max_question_skeleton_rows": max_skeleton_rows,
            "top_question_skeleton_share": (max_skeleton_rows / total_pairs) if total_pairs else 0.0,
        },
    }


def _parse_tiff_tag_names(tiff_data: bytes) -> tuple[set[str], str]:
    """Parse TIFF IFD entries for tag names only; never read tag value payloads."""
    if len(tiff_data) < 8:
        return set(), "malformed"
    endian_marker = tiff_data[:2]
    if endian_marker == b"II":
        endian = "<"
    elif endian_marker == b"MM":
        endian = ">"
    else:
        return set(), "malformed"
    magic, first_ifd = struct.unpack_from(f"{endian}HI", tiff_data, 2)
    if magic != 42:
        return set(), "malformed"
    if first_ifd == 0:
        return set(), "parsed"

    tag_names: set[str] = set()
    visited: set[int] = set()
    queue: list[tuple[int, str]] = [(first_ifd, "IFD0")]
    malformed = False
    parsed_ifds = 0

    while queue and parsed_ifds < _MAX_IFDS:
        offset, kind = queue.pop(0)
        if offset == 0 or offset in visited:
            continue
        if offset < 8 or offset + 2 > len(tiff_data):
            malformed = True
            continue
        visited.add(offset)
        parsed_ifds += 1
        entry_count = struct.unpack_from(f"{endian}H", tiff_data, offset)[0]
        if entry_count > _MAX_IFD_ENTRIES:
            malformed = True
            continue
        table_end = offset + 2 + entry_count * 12
        if table_end + 4 > len(tiff_data):
            malformed = True
            continue
        table = ExifTags.GPSTAGS if kind == "GPSInfo" else ExifTags.TAGS
        for i in range(entry_count):
            entry_pos = offset + 2 + i * 12
            tag, field_type, count, val_bytes = struct.unpack_from(f"{endian}HHI4s", tiff_data, entry_pos)
            name = table.get(tag)
            tag_names.add(name if isinstance(name, str) else f"Tag_0x{tag:04X}")
            if kind != "GPSInfo" and tag in _SUB_IFD_TAGS and field_type in (4, 13) and count == 1:
                sub_offset = struct.unpack(f"{endian}I", val_bytes)[0]
                if 8 <= sub_offset < len(tiff_data) and sub_offset not in visited:
                    queue.append((sub_offset, _SUB_IFD_TAGS[tag]))
                elif sub_offset != 0:
                    malformed = True
        next_ifd = struct.unpack_from(f"{endian}I", tiff_data, table_end)[0]
        if next_ifd != 0:
            if 8 <= next_ifd < len(tiff_data) and next_ifd not in visited:
                queue.append((next_ifd, "IFD"))
            else:
                malformed = True

    if queue:
        malformed = True
    return tag_names, "malformed" if malformed else "parsed"


def _xml_local_name(raw_name: bytes) -> str | None:
    try:
        decoded = raw_name.decode("ascii")
    except UnicodeDecodeError:
        return None
    if ":" in decoded:
        prefix, local = decoded.split(":", 1)
        if prefix == "xmlns":
            return None
        candidate = local
    else:
        if decoded == "xmlns":
            return None
        candidate = decoded
    return candidate if _SAFE_XML_LOCAL_NAME.fullmatch(candidate) else None


def _scan_xmp_names(xmp_bytes: bytes) -> tuple[set[str], set[str], bool, bool, bool]:
    """Scan XMP bytes without Expat/XML decoding for element and attribute local names only."""
    if len(xmp_bytes) > _MAX_XMP_BYTES:
        return set(), set(), bool(_DTD_OR_ENTITY_RE.search(xmp_bytes[:_MAX_XMP_BYTES])), True, False
    if _DTD_OR_ENTITY_RE.search(xmp_bytes):
        return set(), set(), True, False, False

    elements: set[str] = set()
    attributes: set[str] = set()
    tokens = 0
    pos = 0
    size = len(xmp_bytes)
    truncated = False
    malformed = False

    while pos < size:
        lt = xmp_bytes.find(b"<", pos)
        if lt < 0:
            break
        if xmp_bytes.startswith(b"<!--", lt):
            end = xmp_bytes.find(b"-->", lt + 4)
            if end < 0:
                break
            pos = end + 3
            continue
        if xmp_bytes.startswith(b"<![CDATA[", lt):
            end = xmp_bytes.find(b"]]>", lt + 9)
            if end < 0:
                break
            pos = end + 3
            continue
        if xmp_bytes.startswith(b"<?", lt):
            end = xmp_bytes.find(b"?>", lt + 2)
            if end < 0:
                break
            pos = end + 2
            continue
        if xmp_bytes.startswith((b"</", b"<!"), lt):
            gt = xmp_bytes.find(b">", lt + 2)
            if gt < 0:
                break
            pos = gt + 1
            continue

        # Start tag: advance past name, then scan attribute names outside quoted values.
        cursor = lt + 1
        while cursor < size and xmp_bytes[cursor] in b" \t\r\n":
            cursor += 1
        name_start = cursor
        while cursor < size and xmp_bytes[cursor] not in b" \t\r\n/>=":
            cursor += 1
        local_el = _xml_local_name(xmp_bytes[name_start:cursor])
        if local_el is not None:
            elements.add(local_el)
            tokens += 1
            if tokens >= _MAX_XMP_TOKENS:
                truncated = True
                break

        while cursor < size:
            while cursor < size and xmp_bytes[cursor] in b" \t\r\n":
                cursor += 1
            if cursor >= size:
                break
            ch = xmp_bytes[cursor]
            if ch == ord(">"):
                cursor += 1
                break
            if ch == ord("/"):
                cursor += 1
                if cursor < size and xmp_bytes[cursor] == ord(">"):
                    cursor += 1
                break
            attr_start = cursor
            while cursor < size and xmp_bytes[cursor] not in b" \t\r\n=/>":
                cursor += 1
            attr_raw = xmp_bytes[attr_start:cursor]
            while cursor < size and xmp_bytes[cursor] in b" \t\r\n":
                cursor += 1
            if cursor < size and xmp_bytes[cursor] == ord("="):
                local_attr = _xml_local_name(attr_raw)
                if local_attr is not None:
                    attributes.add(local_attr)
                    tokens += 1
                    if tokens >= _MAX_XMP_TOKENS:
                        truncated = True
                        break
                cursor += 1
                while cursor < size and xmp_bytes[cursor] in b" \t\r\n":
                    cursor += 1
                if cursor < size and xmp_bytes[cursor] in (ord('"'), ord("'")):
                    quote = xmp_bytes[cursor]
                    end_quote = xmp_bytes.find(bytes([quote]), cursor + 1)
                    if end_quote < 0:
                        malformed = True
                        cursor = size
                        break
                    cursor = end_quote + 1
                else:
                    # Malformed unquoted value: consume through whitespace or tag close
                    # so embedded '=' characters cannot be misparsed as attribute names.
                    malformed = True
                    while cursor < size and xmp_bytes[cursor] not in b" \t\r\n>":
                        if (
                            xmp_bytes[cursor] == ord("/")
                            and cursor + 1 < size
                            and xmp_bytes[cursor + 1] == ord(">")
                        ):
                            break
                        cursor += 1
            elif cursor == attr_start:
                cursor += 1
        pos = cursor
        if truncated:
            break

    return elements, attributes, False, truncated, malformed


def _parse_iptc_tag_names(app13_data: bytes) -> tuple[set[str], str]:
    """Extract IPTC record:dataset IDs (and known static names) from Photoshop APP13."""
    if not app13_data.startswith(_PHOTOSHOP_PREFIX):
        return set(), "absent"
    pos = len(_PHOTOSHOP_PREFIX)
    size = len(app13_data)
    tag_ids: set[str] = set()
    malformed = False
    records = 0

    while pos + 12 <= size and records < _MAX_IPTC_RECORDS:
        if app13_data[pos : pos + 4] != b"8BIM":
            malformed = True
            break
        resource_id = struct.unpack_from(">H", app13_data, pos + 4)[0]
        name_len = app13_data[pos + 6]
        padded_name_len = 1 + name_len + ((1 + name_len) % 2)
        size_pos = pos + 6 + padded_name_len
        if size_pos + 4 > size:
            malformed = True
            break
        data_size = struct.unpack_from(">I", app13_data, size_pos)[0]
        data_start = size_pos + 4
        data_end = data_start + data_size
        if data_end > size:
            malformed = True
            break
        if resource_id == 0x0404:
            cursor = data_start
            while cursor + 5 <= data_end and records < _MAX_IPTC_RECORDS:
                if app13_data[cursor] != 0x1C:
                    malformed = True
                    break
                rec_num = app13_data[cursor + 1]
                ds_num = app13_data[cursor + 2]
                raw_len = struct.unpack_from(">H", app13_data, cursor + 3)[0]
                cursor += 5
                if raw_len & 0x8000:
                    len_bytes = raw_len & 0x7FFF
                    if len_bytes == 0 or len_bytes > 8 or cursor + len_bytes > data_end:
                        malformed = True
                        break
                    val_len = int.from_bytes(app13_data[cursor : cursor + len_bytes], "big")
                    cursor += len_bytes
                else:
                    val_len = raw_len
                if cursor + val_len > data_end:
                    malformed = True
                    break
                label = _KNOWN_IPTC_TAGS.get((rec_num, ds_num))
                tag_ids.add(f"{rec_num}:{ds_num}({label})" if label else f"{rec_num}:{ds_num}")
                records += 1
                cursor += val_len
        pos = data_end + (data_size % 2)

    return tag_ids, "malformed" if malformed else "parsed"


def _empty_metadata_summary() -> dict[str, Any]:
    return {
        "exif_count": 0,
        "exif_bytes": 0,
        "exif_tags": set(),
        "exif_status": "absent",
        "xmp_count": 0,
        "xmp_bytes": 0,
        "xmp_elements": set(),
        "xmp_attributes": set(),
        "xmp_has_dtd_or_entity": False,
        "xmp_has_extension": False,
        "xmp_truncated_scan": False,
        "xmp_malformed": False,
        "iptc_count": 0,
        "iptc_bytes": 0,
        "iptc_tags": set(),
        "iptc_status": "absent",
        "com_count": 0,
        "com_bytes": 0,
        "png_text_count": 0,
        "png_text_bytes": 0,
        "png_text_chunks": {"tEXt": 0, "iTXt": 0, "zTXt": 0},
        "png_text_keywords": set(),
        "icc_count": 0,
        "icc_bytes": 0,
        "png_time_count": 0,
        "png_time_bytes": 0,
        "other_app_count": 0,
        "other_app_bytes": 0,
    }


def _merge_status(current: str, incoming: str) -> str:
    if current == "malformed" or incoming == "malformed":
        return "malformed"
    if incoming != "absent":
        return incoming
    return current


def _parse_jpeg_metadata(data: bytes) -> dict[str, Any]:
    meta = _empty_metadata_summary()
    pos = 2
    size = len(data)
    segments = 0
    saw_scan_or_eoi = False

    while pos < size:
        if data[pos] != 0xFF:
            raise ValueError("corrupt JPEG marker framing")
        while pos < size and data[pos] == 0xFF:
            pos += 1
        if pos >= size:
            raise ValueError("truncated JPEG marker")
        marker = data[pos]
        pos += 1
        segments += 1
        if segments > _MAX_SEGMENTS:
            raise ValueError("too many JPEG segments")
        if marker == 0x00:
            raise ValueError("invalid stuffed zero marker in JPEG header")
        if marker == 0xD9:
            saw_scan_or_eoi = True
            break
        if marker in (0x01, 0xD8) or 0xD0 <= marker <= 0xD7:
            continue
        if pos + 2 > size:
            raise ValueError("truncated JPEG segment length")
        seg_len = struct.unpack_from(">H", data, pos)[0]
        if seg_len < 2 or pos + seg_len > size:
            raise ValueError("truncated JPEG segment")
        if marker == 0xDA:
            saw_scan_or_eoi = True
            break
        payload = data[pos + 2 : pos + seg_len]
        if marker == 0xE1:
            if payload.startswith(_EXIF_PREFIX):
                tags, status = _parse_tiff_tag_names(payload[len(_EXIF_PREFIX) :])
                meta["exif_count"] += 1
                meta["exif_bytes"] += len(payload)
                meta["exif_tags"].update(tags)
                meta["exif_status"] = _merge_status(meta["exif_status"], status)
            elif payload.startswith(_XMP_PREFIX):
                els, attrs, has_dtd, truncated, xmp_malformed = _scan_xmp_names(payload[len(_XMP_PREFIX) :])
                meta["xmp_count"] += 1
                meta["xmp_bytes"] += len(payload)
                meta["xmp_elements"].update(els)
                meta["xmp_attributes"].update(attrs)
                meta["xmp_has_dtd_or_entity"] = meta["xmp_has_dtd_or_entity"] or has_dtd
                meta["xmp_truncated_scan"] = meta["xmp_truncated_scan"] or truncated
                meta["xmp_malformed"] = meta["xmp_malformed"] or xmp_malformed
            elif payload.startswith(_XMP_EXT_PREFIX):
                meta["xmp_count"] += 1
                meta["xmp_bytes"] += len(payload)
                meta["xmp_has_extension"] = True
            else:
                meta["other_app_count"] += 1
                meta["other_app_bytes"] += len(payload)
        elif marker == 0xED:
            if payload.startswith(_PHOTOSHOP_PREFIX):
                tags, status = _parse_iptc_tag_names(payload)
                meta["iptc_count"] += 1
                meta["iptc_bytes"] += len(payload)
                meta["iptc_tags"].update(tags)
                meta["iptc_status"] = _merge_status(meta["iptc_status"], status)
            else:
                meta["other_app_count"] += 1
                meta["other_app_bytes"] += len(payload)
        elif marker == 0xFE:
            meta["com_count"] += 1
            meta["com_bytes"] += len(payload)
        elif marker == 0xE2 and payload.startswith(b"ICC_PROFILE\x00"):
            meta["icc_count"] += 1
            meta["icc_bytes"] += len(payload)
        elif marker == 0xE0 and payload.startswith((b"JFIF\x00", b"JFXX\x00")):
            pass
        elif 0xE0 <= marker <= 0xEF:
            meta["other_app_count"] += 1
            meta["other_app_bytes"] += len(payload)
        pos += seg_len

    if not saw_scan_or_eoi:
        raise ValueError("truncated JPEG stream missing SOS/EOI")
    return meta


def _parse_png_metadata(data: bytes) -> dict[str, Any]:
    meta = _empty_metadata_summary()
    pos = len(_PNG_MAGIC)
    size = len(data)
    chunks = 0
    saw_iend = False

    while pos < size:
        if pos + 12 > size:
            raise ValueError("truncated PNG chunk header")
        length = struct.unpack_from(">I", data, pos)[0]
        chunk_type = data[pos + 4 : pos + 8]
        if not chunk_type.isalpha() or any(byte >= 128 for byte in chunk_type):
            raise ValueError("corrupt PNG chunk type")
        if pos + 12 + length > size:
            raise ValueError("truncated PNG chunk payload")
        chunks += 1
        if chunks > _MAX_SEGMENTS:
            raise ValueError("too many PNG chunks")
        payload = data[pos + 8 : pos + 8 + length]
        pos += 12 + length

        if chunk_type in (b"tEXt", b"iTXt", b"zTXt"):
            kind = chunk_type.decode("ascii")
            nul = payload.find(b"\x00")
            if nul <= 0:
                keyword = "<nonstandard_keyword>"
            else:
                raw_kw = payload[:nul].decode("latin-1")
                keyword = raw_kw if _SAFE_PNG_KEYWORD.fullmatch(raw_kw) else "<nonstandard_keyword>"
            # Never decompress zTXt/iTXt payloads or read text values.
            meta["png_text_count"] += 1
            meta["png_text_bytes"] += len(payload)
            meta["png_text_chunks"][kind] += 1
            meta["png_text_keywords"].add(keyword)
        elif chunk_type == b"eXIf":
            tags, status = _parse_tiff_tag_names(payload)
            meta["exif_count"] += 1
            meta["exif_bytes"] += len(payload)
            meta["exif_tags"].update(tags)
            meta["exif_status"] = _merge_status(meta["exif_status"], status)
        elif chunk_type == b"iCCP":
            meta["icc_count"] += 1
            meta["icc_bytes"] += len(payload)
        elif chunk_type == b"tIME":
            meta["png_time_count"] += 1
            meta["png_time_bytes"] += len(payload)
        elif chunk_type == b"IEND":
            if length != 0:
                raise ValueError("corrupt PNG IEND chunk")
            saw_iend = True
            break

    if not saw_iend:
        raise ValueError("truncated PNG missing IEND chunk")
    return meta


def _finalize_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    categories: list[str] = []
    if meta["exif_count"]:
        categories.append("exif")
    if meta["xmp_count"]:
        categories.append("xmp")
    if meta["iptc_count"]:
        categories.append("iptc")
    if meta["com_count"]:
        categories.append("com")
    if meta["png_text_count"]:
        categories.append("png_text")
    if meta["icc_count"]:
        categories.append("icc")
    if meta["png_time_count"]:
        categories.append("png_time")
    if meta["other_app_count"]:
        categories.append("other_app")

    metadata_chunks = (
        meta["exif_count"]
        + meta["xmp_count"]
        + meta["iptc_count"]
        + meta["com_count"]
        + meta["png_text_count"]
        + meta["icc_count"]
        + meta["png_time_count"]
        + meta["other_app_count"]
    )
    metadata_bytes = (
        meta["exif_bytes"]
        + meta["xmp_bytes"]
        + meta["iptc_bytes"]
        + meta["com_bytes"]
        + meta["png_text_bytes"]
        + meta["icc_bytes"]
        + meta["png_time_bytes"]
        + meta["other_app_bytes"]
    )
    return {
        "has_metadata": metadata_chunks > 0,
        "metadata_chunks": metadata_chunks,
        "metadata_bytes": metadata_bytes,
        "categories": categories,
        "exif": {
            "present": meta["exif_count"] > 0,
            "count": meta["exif_count"],
            "bytes": meta["exif_bytes"],
            "tag_names": sorted(meta["exif_tags"]),
            "parse_status": meta["exif_status"],
        },
        "xmp": {
            "present": meta["xmp_count"] > 0,
            "count": meta["xmp_count"],
            "bytes": meta["xmp_bytes"],
            "element_names": sorted(meta["xmp_elements"]),
            "attribute_names": sorted(meta["xmp_attributes"]),
            "has_dtd_or_entity": meta["xmp_has_dtd_or_entity"],
            "has_extension": meta["xmp_has_extension"],
            "truncated_scan": meta["xmp_truncated_scan"],
            "malformed": meta["xmp_malformed"],
        },
        "iptc": {
            "present": meta["iptc_count"] > 0,
            "count": meta["iptc_count"],
            "bytes": meta["iptc_bytes"],
            "tag_ids": sorted(meta["iptc_tags"]),
            "parse_status": meta["iptc_status"],
        },
        "com": {
            "present": meta["com_count"] > 0,
            "count": meta["com_count"],
            "bytes": meta["com_bytes"],
        },
        "png_text": {
            "present": meta["png_text_count"] > 0,
            "count": meta["png_text_count"],
            "bytes": meta["png_text_bytes"],
            "chunk_counts": dict(meta["png_text_chunks"]),
            "keywords": sorted(meta["png_text_keywords"]),
        },
        "icc": {
            "present": meta["icc_count"] > 0,
            "count": meta["icc_count"],
            "bytes": meta["icc_bytes"],
        },
        "png_time": {
            "present": meta["png_time_count"] > 0,
            "count": meta["png_time_count"],
            "bytes": meta["png_time_bytes"],
        },
        "other_app": {
            "present": meta["other_app_count"] > 0,
            "count": meta["other_app_count"],
            "bytes": meta["other_app_bytes"],
        },
    }


def _decode_strict(data: bytes) -> tuple[str, str, int, int, Image.Image, bool, bool]:
    """Decode PNG/JPEG strictly under the shared process lock with bomb guards."""
    with _IMAGE_DECODE_LOCK:
        previous_truncated = ImageFile.LOAD_TRUNCATED_IMAGES
        previous_max_pixels = Image.MAX_IMAGE_PIXELS
        ImageFile.LOAD_TRUNCATED_IMAGES = False
        if previous_max_pixels is None:
            Image.MAX_IMAGE_PIXELS = _MAX_IMAGE_PIXELS_FALLBACK
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning, module=r"^PIL\.")
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                try:
                    with Image.open(io.BytesIO(data)) as image:
                        if image.format not in {"PNG", "JPEG"}:
                            raise ValueError(f"unsupported image format: {image.format}")
                        image.verify()
                    with Image.open(io.BytesIO(data)) as image:
                        if image.format not in {"PNG", "JPEG"}:
                            raise ValueError(f"unsupported image format: {image.format}")
                        image.load()
                        fmt = image.format
                        orig_mode = image.mode
                        orig_w, orig_h = image.size
                        orientation_applied = False
                        exif_error = False
                        transposed = image
                        try:
                            orientation = image.getexif().get(274, 1)
                            if orientation in {2, 3, 4, 5, 6, 7, 8}:
                                transposed = ImageOps.exif_transpose(image)
                                orientation_applied = True
                        except (SyntaxError, ValueError, OSError, struct.error):
                            orientation_applied = False
                            exif_error = True
                            transposed = image
                        # Copy into a detached Image before exiting the context manager.
                        detached = transposed.copy()
                        if "transparency" in image.info and "transparency" not in detached.info:
                            detached.info["transparency"] = image.info["transparency"]
                        return fmt, orig_mode, orig_w, orig_h, detached, orientation_applied, exif_error
                except Image.DecompressionBombWarning as exc:
                    raise Image.DecompressionBombError("image exceeds pixel limit") from exc
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES = previous_truncated
            Image.MAX_IMAGE_PIXELS = previous_max_pixels


def _image_metrics(image: Image.Image) -> tuple[int, bool, float]:
    """Return (bit_depth, has_alpha, pixel_std_0_255) across common PNG/JPEG modes."""
    mode = image.mode
    if mode == "1":
        arr = np.asarray(image, dtype=np.float64) * 255.0
        return 1, False, float(np.std(arr))
    if mode == "L":
        has_alpha = image.info.get("transparency") is not None
        arr = np.asarray(image, dtype=np.float64)
        return 8, has_alpha, float(np.std(arr))
    if mode == "LA":
        arr = np.asarray(image, dtype=np.float64)[..., 0]
        return 8, True, float(np.std(arr))
    if mode in {"I;16", "I;16B", "I;16L"}:
        arr = np.asarray(image, dtype=np.float64) / 257.0
        return 16, False, float(np.std(arr))
    if mode == "RGB":
        has_alpha = image.info.get("transparency") is not None
        arr = np.asarray(image, dtype=np.float64)
        return 8, has_alpha, float(np.std(arr))
    if mode == "RGBA":
        arr = np.asarray(image, dtype=np.float64)[..., :3]
        return 8, True, float(np.std(arr))
    if mode == "P":
        has_alpha = image.info.get("transparency") is not None
        converted = image.convert("RGBA" if has_alpha else "RGB")
        arr = np.asarray(converted, dtype=np.float64)
        if has_alpha:
            arr = arr[..., :3]
        return 8, has_alpha, float(np.std(arr))
    if mode == "PA":
        converted = image.convert("RGBA")
        arr = np.asarray(converted, dtype=np.float64)[..., :3]
        return 8, True, float(np.std(arr))
    converted = image.convert("RGB")
    arr = np.asarray(converted, dtype=np.float64)
    return 8, False, float(np.std(arr))


def audit_image_hygiene(
    raw: bytes,
    *,
    low_std_threshold: float = 2.0,
    max_aspect_ratio: float = 8.0,
    min_side: int = 64,
) -> dict[str, Any]:
    """Audit PNG/JPEG metadata key presence and basic pixel/geometry flags with zero value leaks."""
    if not isinstance(raw, (bytes, bytearray)):
        raise TypeError("raw must be bytes or bytearray")
    std_thr = _validate_float(low_std_threshold, "low_std_threshold", minimum=0.0)
    aspect_thr = _validate_float(max_aspect_ratio, "max_aspect_ratio", minimum=1.0)
    min_px = _validate_int(min_side, "min_side", minimum=1)

    data = bytes(raw)
    if data.startswith(_JPEG_SOI):
        raw_meta = _parse_jpeg_metadata(data)
    elif data.startswith(_PNG_MAGIC):
        raw_meta = _parse_png_metadata(data)
    else:
        raise ValueError("unsupported image format: expected PNG or JPEG")

    meta = _finalize_metadata(raw_meta)
    fmt, orig_mode, orig_w, orig_h, transposed, orientation_applied, exif_error = _decode_strict(data)
    if exif_error:
        meta["exif"]["parse_status"] = "malformed"
    try:
        oriented_w, oriented_h = transposed.size
        bit_depth, has_alpha, pixel_std = _image_metrics(transposed)
    finally:
        transposed.close()

    aspect_ratio = float(max(oriented_w, oriented_h) / min(oriented_w, oriented_h))
    low_std = pixel_std < std_thr
    extreme_aspect = aspect_ratio > aspect_thr
    low_res = min(oriented_w, oriented_h) < min_px

    return {
        "version": IMAGE_HYGIENE_VERSION,
        "format": fmt,
        "mode": orig_mode,
        "bit_depth": bit_depth,
        "has_alpha": has_alpha,
        "width": orig_w,
        "height": orig_h,
        "oriented_width": oriented_w,
        "oriented_height": oriented_h,
        "orientation_applied": orientation_applied,
        "aspect_ratio": aspect_ratio,
        "pixel_std": pixel_std,
        "bytes": len(data),
        **meta,
        "flags": {
            "low_std": low_std,
            "extreme_aspect_ratio": extreme_aspect,
            "low_resolution": low_res,
            "has_metadata": meta["has_metadata"],
        },
    }


def strip_image_metadata(
    raw: bytes,
    *,
    output_format: str | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Return metadata-free training-view image bytes without modifying source bytes or disk.

    Mode ``CMYK`` is rejected explicitly for both output formats because Pillow emits an
    ``APP14`` Adobe marker on ``CMYK`` JPEG saves and cannot write ``CMYK`` directly as PNG.
    """
    before = audit_image_hygiene(raw)
    if output_format is None:
        target_format = before["format"]
    elif isinstance(output_format, str) and output_format.upper() in {"PNG", "JPEG"}:
        target_format = output_format.upper()
    else:
        raise ValueError("output_format must be None, 'PNG', or 'JPEG'")

    data = bytes(raw)
    _, orig_mode, _, _, transposed, orientation_applied, exif_error = _decode_strict(data)
    try:
        if exif_error:
            raise ValueError("Malformed image EXIF metadata; cannot safely determine orientation.") from None
        if target_format == "JPEG" and orig_mode == "CMYK":
            raise ValueError("Image mode 'CMYK' is not supported for metadata-stripped JPEG export.")
        if target_format == "PNG" and (orig_mode == "CMYK" or transposed.mode == "CMYK"):
            raise ValueError("Image mode 'CMYK' cannot be written directly as PNG.")
        if target_format == "JPEG" and orig_mode in _JPEG_INCOMPATIBLE_MODES:
            raise ValueError(f"image mode {orig_mode} is incompatible with JPEG output")
        if target_format == "JPEG" and transposed.mode not in {"L", "RGB"}:
            raise ValueError(f"image mode {transposed.mode} is incompatible with JPEG output")
        if target_format == "PNG" and transposed.mode == "P":
            working = transposed.convert("RGBA" if transposed.info.get("transparency") is not None else "RGB")
        elif target_format == "PNG" and transposed.mode == "L" and transposed.info.get("transparency") is not None:
            working = transposed.convert("LA")
        elif target_format == "PNG" and transposed.mode == "RGB" and transposed.info.get("transparency") is not None:
            working = transposed.convert("RGBA")
        elif target_format == "PNG" and transposed.mode in {"I;16B", "I;16L"}:
            working = transposed.convert("I;16")
        else:
            working = transposed

        try:
            out_mode = working.mode
            out_size = working.size
            pixel_bytes = working.tobytes()
        finally:
            if working is not transposed:
                working.close()
    finally:
        transposed.close()

    clean_image = Image.frombytes(out_mode, out_size, pixel_bytes)
    buffer = io.BytesIO()
    try:
        if target_format == "JPEG":
            clean_image.save(buffer, format="JPEG", quality=95)
        else:
            clean_image.save(buffer, format="PNG")
    finally:
        clean_image.close()

    clean_bytes = buffer.getvalue()
    after = audit_image_hygiene(clean_bytes)
    if after["has_metadata"]:
        raise RuntimeError("stripped image still contains metadata")

    receipt = {
        "version": STRIP_METADATA_VERSION,
        "original_sha256": hashlib.sha256(data).hexdigest(),
        "clean_sha256": hashlib.sha256(clean_bytes).hexdigest(),
        "original_bytes": len(data),
        "clean_bytes": len(clean_bytes),
        "original_format": before["format"],
        "output_format": target_format,
        "orientation_applied": orientation_applied,
        "mode": after["mode"],
        "bit_depth": after["bit_depth"],
        "stripped_chunks": before["metadata_chunks"],
        "stripped_metadata_bytes": before["metadata_bytes"],
        "remaining_metadata_chunks": 0,
    }
    return clean_bytes, receipt
