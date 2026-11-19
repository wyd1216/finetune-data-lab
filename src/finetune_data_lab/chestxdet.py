"""Pinned ChestX-Det source adapter. Fetch only the frozen sample's ZIP members."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import struct
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile
import zlib

from .annotation_geometry import derive_positive_facts
from .storage import RunLock, digest

REVISION = "d82eb07e66aae1423ba2502522bafaf10cdceb0d"
BASE = f"https://raw.githubusercontent.com/Deepwise-AILab/ChestX-Det-Dataset/{REVISION}/"
ARCHIVE = "https://resource.deepwise.com/ChestX-Det/train_data.zip"
ARCHIVE_SIZE = 1219964333
DIRECTORY_START = 1219707110
TRAIN = "ChestX_Det_train.json"
TEST = "ChestX_Det_test.json"
PINS = {
    TRAIN: "1de7dc214e1436e37868b0f035c1c000da3510ea86dac6621fe412d542eabd3c",
    TEST: "c511a004504a137ba9e31968d5226f7f436ac08a2b6940d5f1b77f78855ba532",
    "LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    "train.directory": "1b54975595146083b451c03e4eeba5ae32ecaaca2f6b5c3fc9a8b6329f9d412a",
}
CONCEPTS = {
    "Atelectasis": "atelectasis", "Calcification": "calcification", "Cardiomegaly": "cardiomegaly",
    "Consolidation": "consolidation", "Diffuse Nodule": "diffuse nodules", "Effusion": "pleural effusion",
    "Emphysema": "emphysema", "Fibrosis": "fibrosis", "Fracture": "fracture", "Mass": "mass",
    "Nodule": "nodule", "Pleural Thickening": "pleural thickening", "Pneumothorax": "pneumothorax",
}


INSTRUCTION = ("Describe the visible findings within these annotation categories: "
               + ", ".join(CONCEPTS.values()) + ". Include image-plane location or extent where supported.")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked_bytes(path, checksum):
    raw = path.read_bytes()
    if sha(raw) != checksum:
        raise ValueError(f"Changed source: {path.name}")
    return raw


def select(rows, seed=42):
    """Cover all available concepts before filling the fixed stratum quotas."""
    strata = {0: [], 1: [], 2: []}
    for row in rows:
        strata[min(2, len(row["syms"]))].append(row)
    selected, comparison, covered = [], [], set()
    for group, count in ((1, 45), (2, 45), (0, 10)):
        pool = sorted(strata[group], key=lambda r: digest([seed, r["file_name"]]))
        if len(pool) < count:
            raise ValueError("Insufficient candidates in the pinned source stratum")
        chosen = []
        for _ in range(count):
            index = max(range(len(pool)), key=lambda i: len(set(pool[i]["syms"]) - covered))
            row = pool.pop(index)
            covered.update(row["syms"])
            chosen.append(row)
        selected.extend(chosen)
        if group:
            comparison.extend(r["file_name"] for r in sorted(chosen, key=lambda r: digest(
                ["comparison", seed, r["file_name"]]))[:10])
    return selected, comparison


def fetch(url, *, start=None, size=None):
    limit = size if size is not None else 16_000_000
    headers = {"Accept-Encoding": "identity"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{start + size - 1}"
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers), timeout=60) as response:
                if start is not None and (response.status != 206 or response.headers.get("Content-Range") !=
                        f"bytes {start}-{start + size - 1}/{ARCHIVE_SIZE}"):
                    raise ValueError("Unexpected source archive range")
                data = response.read(limit + 1)
                if len(data) > limit or (size is not None and len(data) != size):
                    raise OSError("Incomplete or oversized source response")
                return data
        except (OSError, EOFError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def atomic_bytes(path, data):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def directory(source):
    # zipfile adjusts offsets relative to this directory-only buffer.
    with ZipFile(io.BytesIO(checked_bytes(source / "train.directory", PINS["train.directory"]))) as archive:
        items = sorted(archive.infolist(), key=lambda i: i.header_offset)
    ends = [i.header_offset + DIRECTORY_START for i in items[1:]] + [DIRECTORY_START]
    return {i.filename: (i, i.header_offset + DIRECTORY_START, end) for i, end in zip(items, ends)}


def verify_member(data, info):
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        raise ValueError(f"Image differs from pinned ZIP directory: {info.filename}")


def acquire(source: Path):
    with RunLock(source):
        for name, checksum in PINS.items():
            path = source / name
            if not path.exists():
                data = (fetch(ARCHIVE, start=DIRECTORY_START, size=ARCHIVE_SIZE - DIRECTORY_START)
                        if name == "train.directory" else fetch(BASE + name))
                if sha(data) != checksum:
                    raise ValueError(f"Downloaded source checksum mismatch: {name}")
                atomic_bytes(path, data)
            checked_bytes(path, checksum)
        rows, _ = select(json.loads((source / TRAIN).read_bytes()))
        entries = directory(source)
        images = source / "images"
        images.mkdir(exist_ok=True)

        def download(row):
            name = row["file_name"]
            path = images / name
            info, start, end = entries["train/" + name]
            if path.exists():
                verify_member(path.read_bytes(), info)
                return
            if not (0 < end-start < 5_000_000 and 0 < info.file_size < 5_000_000):
                raise ValueError("Unexpected archive member extent")
            raw = fetch(ARCHIVE, start=start, size=end-start)
            name_len, extra = struct.unpack_from("<HH", raw, 26)
            if raw[:4] != b"PK\x03\x04" or raw[30:30+name_len].decode() != info.filename:
                raise ValueError("Invalid ZIP member identity")
            offset = 30 + name_len + extra
            payload = raw[offset:offset + info.compress_size]
            if info.compress_type == 8:
                decoder = zlib.decompressobj(-15)
                data = decoder.decompress(payload, info.file_size + 1)
                if not decoder.eof or decoder.unused_data:
                    raise ValueError("Invalid compressed PNG member")
            elif info.compress_type == 0:
                data = payload
            else:
                raise ValueError("Unsupported PNG compression")
            verify_member(data, info)
            atomic_bytes(path, data)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(download, rows))


def derive(row, width, height, condition):
    """Map the pinned source vocabulary and preserve raw instance ordering."""
    try:
        concepts = [CONCEPTS[label] for label in row["syms"]]
    except KeyError as exc:
        raise ValueError("unknown_source_label") from exc
    return derive_positive_facts(concepts, width=width, height=height, condition=condition,
                                 boxes=row.get("boxes"), polygons=row.get("polygons"))
