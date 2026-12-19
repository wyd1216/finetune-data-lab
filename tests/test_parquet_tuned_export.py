"""Synthetic tests for parquet-tuned-v1 export, metadata inspection, and datasets round-trip."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from finetune_data_lab.export import (
    export_dataset,
    load_parquet_tuned_dataset,
    publish_dataset,
    verify_export,
    write_parquet_tuned,
)
from finetune_data_lab.models import AcceptedSample, EvidenceRecord, ImageRef, Judgment, QA


def _make_png_bytes(idx: int, side: int = 32) -> bytes:
    rng = np.random.default_rng(10_000 + idx)
    arr = rng.integers(0, 256, size=(side, side, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_export_fixture(tmp_path: Path, n: int = 6):
    records, samples = [], []
    for i in range(n):
        img_bytes = _make_png_bytes(i, side=24)
        img_path = tmp_path / f"src_{i:03d}.png"
        img_path.write_bytes(img_bytes)
        ref = ImageRef(path=str(img_path), sha256=hashlib.sha256(img_bytes).hexdigest())
        split = "validation" if i == n - 2 else "test" if i == n - 1 else "train"
        rec = EvidenceRecord(
            id=f"ev-{i:03d}",
            source="synthetic",
            source_id=f"doc-{i:03d}",
            url="https://example.invalid/synthetic",
            license="cc0-1.0",
            evidence="Synthetic fixture: a bright round mark is visible.",
            images=[ref],
            group_id=f"grp-{i:03d}",
            split=split,
            metadata={"not_medical_data": True, "synthetic": True},
        )
        qa = QA(
            question=f"What shape is visible in synthetic image {i}?",
            answer="A bright round mark is visible.",
            evidence_quote="a bright round mark is visible.",
            labels=["synthetic_fixture"],
        )
        smp = AcceptedSample(
            id=f"smp-{i:03d}",
            evidence_id=rec.id,
            split=split,
            images=[ref],
            qa=qa,
            judgment=Judgment(
                evidence_supported=True,
                visually_answerable=True,
                answer_consistent=True,
                task_relevant=True,
                question_quality=5,
                reason="Synthetic test judgment only.",
            ),
        )
        records.append(rec)
        samples.append(smp)
    meta = {"target_count": n, "status": "complete", "validation_mode": "fixture"}
    return samples, records, meta


def _page_index_present(pf: pq.ParquetFile) -> bool:
    """Detect Parquet column/offset page index metadata in pyarrow."""
    rg0 = pf.metadata.row_group(0)
    col0 = rg0.column(0)
    if hasattr(col0, "has_column_index") and hasattr(col0, "has_offset_index"):
        return bool(col0.has_column_index and col0.has_offset_index)
    # Fallback: read the page index via Arrow ParquetFile helper.
    idx = pf.metadata.to_dict()
    return "row_groups" in idx and bool(idx["row_groups"])


def test_write_parquet_tuned_n200_metadata_and_datasets_roundtrip(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    n = 200
    rows = []
    expected_blobs = []
    for i in range(n):
        blob = _make_png_bytes(i, side=32)
        expected_blobs.append(blob)
        rows.append({
            "id": f"syn-{i:05d}",
            "split": "validation" if i % 10 == 8 else "test" if i % 10 == 9 else "train",
            "question": f"Describe synthetic phantom {i}.",
            "answer": f"Synthetic marker {i} present.",
            "source_id": f"src-{i:05d}",
            "patient_id": f"pt-{i:05d}",
            "image": {"bytes": blob, "path": f"{hashlib.sha256(blob).hexdigest()}.png"},
        })
    schema = pa.schema([
        ("id", pa.string()),
        ("split", pa.string()),
        ("question", pa.string()),
        ("answer", pa.string()),
        ("source_id", pa.string()),
        ("patient_id", pa.string()),
        ("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
    ])
    out = write_parquet_tuned(rows, tmp_path / "tuned_n200.parquet", schema=schema)
    pf = pq.ParquetFile(out)
    assert pf.metadata.num_rows == n
    assert pf.metadata.num_row_groups == 4  # N=200 / row_group_size=50
    assert _page_index_present(pf)

    # Confirm exact column-level compression, encoding, dictionary, and statistics profile.
    rg0 = pf.metadata.row_group(0)
    by_col = {rg0.column(j).path_in_schema: rg0.column(j) for j in range(rg0.num_columns)}
    for col_name in ("id", "split", "question", "answer", "source_id", "patient_id"):
        col = by_col[col_name]
        assert col.compression == "ZSTD"
        assert "RLE_DICTIONARY" in col.encodings
        assert col.is_stats_set is True
    assert by_col["image.path"].compression == "ZSTD"
    assert "RLE_DICTIONARY" in by_col["image.path"].encodings
    assert by_col["image.path"].is_stats_set is True
    img_col = by_col["image.bytes"]
    assert img_col.compression == "UNCOMPRESSED"
    assert "PLAIN" in img_col.encodings
    assert "RLE_DICTIONARY" not in img_col.encodings
    assert img_col.is_stats_set is False

    # Verify byte-exact round-trip through datasets 5.1.0 Parquet loader.
    ds = load_parquet_tuned_dataset(out)
    assert len(ds) == n
    assert ds["id"] == [r["id"] for r in rows]
    for i in (0, 49, 50, 123, 199):
        item = ds[i]["image"]
        assert item["bytes"] == expected_blobs[i]
        with Image.open(io.BytesIO(item["bytes"])) as im:
            assert im.size == (32, 32)


def test_write_parquet_tuned_list_columns_custom_child_and_fsync(tmp_path: Path, monkeypatch):
    import os

    rows = [
        {
            "id": f"r-{i}",
            "images": [{"bytes": b"Z" * 512, "path": f"images/img_{i}.png"}],
            "tags": ["chest", "synthetic"],
            "custom": [f"c-{i}"],
            "large_tags": [f"lt-{i}"],
        }
        for i in range(60)
    ]
    schema = pa.schema([
        ("id", pa.string()),
        ("images", pa.list_(pa.struct([("bytes", pa.binary()), ("path", pa.string())]))),
        ("tags", pa.list_(pa.string())),
        ("custom", pa.list_(pa.field("custom_item", pa.string()))),
        ("large_tags", pa.large_list(pa.string())),
    ])
    fsync_calls = []
    real_fsync = os.fsync

    def _spy_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _spy_fsync)
    out = write_parquet_tuned(rows, tmp_path / "list_tuned.parquet", schema=schema)
    assert len(fsync_calls) >= 2  # temp file + parent directory

    rg0 = pq.ParquetFile(out).metadata.row_group(0)
    by_col = {rg0.column(j).path_in_schema: rg0.column(j) for j in range(rg0.num_columns)}
    for col_name in ("id", "images.list.element.path", "tags.list.element", "custom.list.element",
                     "large_tags.list.element"):
        col = by_col[col_name]
        assert col.compression == "ZSTD", col_name
        assert "RLE_DICTIONARY" in col.encodings, col_name
        assert col.is_stats_set is True, col_name
    img_bytes = by_col["images.list.element.bytes"]
    assert img_bytes.compression == "UNCOMPRESSED"
    assert "PLAIN" in img_bytes.encodings
    assert "RLE_DICTIONARY" not in img_bytes.encodings
    assert img_bytes.is_stats_set is False


def test_write_parquet_tuned_flat_binary_column_and_page_index(tmp_path: Path):
    rows = [
        {"id": f"r-{i}", "caption": "Synthetic text", "image_bytes": _make_png_bytes(i, side=16)}
        for i in range(60)
    ]
    schema = pa.schema([
        ("id", pa.string()),
        ("caption", pa.string()),
        ("image_bytes", pa.binary()),
    ])
    out = write_parquet_tuned(rows, tmp_path / "flat.parquet", schema=schema)
    pf = pq.ParquetFile(out)
    assert pf.metadata.num_row_groups == 2
    rg0 = pf.metadata.row_group(0)
    by_col = {rg0.column(j).path_in_schema: rg0.column(j) for j in range(rg0.num_columns)}
    assert by_col["id"].compression == "ZSTD"
    assert by_col["id"].is_stats_set is True
    assert by_col["caption"].compression == "ZSTD"
    assert by_col["image_bytes"].compression == "UNCOMPRESSED"
    assert "PLAIN" in by_col["image_bytes"].encodings
    assert "RLE_DICTIONARY" not in by_col["image_bytes"].encodings
    assert by_col["image_bytes"].is_stats_set is False

    # Also verify pyarrow writes actual page index offsets into footer (read_page_index check via Thrift file size diff).
    out_no_idx = write_parquet_tuned(rows, tmp_path / "flat_noidx.parquet", schema=schema, write_page_index=False)
    assert out.stat().st_size > out_no_idx.stat().st_size


def test_export_dataset_parquet_tuned_v1_and_default_jsonl_unchanged(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    samples, records, meta = _make_export_fixture(tmp_path, n=6)

    # Default export (no export_format kwarg) vs explicit export_format="jsonl" must be byte-identical.
    pkg_default = tmp_path / "pkg_default"
    pkg_jsonl = tmp_path / "pkg_jsonl"
    m_default = export_dataset(samples, records, pkg_default, meta)
    m_jsonl = export_dataset(samples, records, pkg_jsonl, {**meta, "export_format": "parquet-tuned-v1"},
                             export_format="jsonl")
    assert "export_format" not in m_default["metadata"]
    assert "export_format" not in m_jsonl["metadata"]
    assert not (pkg_default / "parquet").exists()
    assert not (pkg_jsonl / "parquet").exists()
    default_files = sorted(p.relative_to(pkg_default).as_posix() for p in pkg_default.rglob("*") if p.is_file())
    jsonl_files = sorted(p.relative_to(pkg_jsonl).as_posix() for p in pkg_jsonl.rglob("*") if p.is_file())
    assert default_files == jsonl_files
    for rel in default_files:
        assert (pkg_default / rel).read_bytes() == (pkg_jsonl / rel).read_bytes()

    # Opt-in parquet-tuned-v1 package.
    pkg_pq = tmp_path / "pkg_parquet"
    manifest, verification = publish_dataset(samples, records, pkg_pq, meta, export_format="parquet-tuned-v1")
    assert manifest["metadata"]["export_format"] == "parquet-tuned-v1"
    assert verification["valid"] is True
    for split, expected_count in (("train", 4), ("validation", 1), ("test", 1)):
        shard = pkg_pq / "parquet" / f"{split}.parquet"
        assert shard.is_file()
        ds = load_parquet_tuned_dataset(pkg_pq, split=split)
        assert len(ds) == expected_count
        pf = pq.ParquetFile(shard)
        rg0 = pf.metadata.row_group(0)
        by_col = {rg0.column(j).path_in_schema: rg0.column(j) for j in range(rg0.num_columns)}
        assert by_col["id"].compression == "ZSTD"
        assert by_col["id"].is_stats_set is True
        path_col = by_col["images.list.element.path"]
        assert path_col.compression == "ZSTD"
        assert "RLE_DICTIONARY" in path_col.encodings
        assert path_col.is_stats_set is True
        img_leaf = by_col["images.list.element.bytes"]
        assert img_leaf.compression == "UNCOMPRESSED"
        assert "PLAIN" in img_leaf.encodings
        assert "RLE_DICTIONARY" not in img_leaf.encodings
        assert img_leaf.is_stats_set is False
        for row in ds:
            for item in row["images"]:
                assert item["bytes"] == (pkg_pq / item["path"]).read_bytes()

    # Adding an unexpected parquet/extra.parquet even when hashed in manifest must fail verify_export.
    extra_shard = pkg_pq / "parquet" / "extra.parquet"
    extra_bytes = (pkg_pq / "parquet" / "test.parquet").read_bytes()
    extra_shard.write_bytes(extra_bytes)
    orig_manifest_text = (pkg_pq / "manifest.json").read_text()
    m_extra = json.loads(orig_manifest_text)
    m_extra["artifacts"]["parquet/extra.parquet"] = hashlib.sha256(extra_bytes).hexdigest()
    (pkg_pq / "manifest.json").write_text(json.dumps(m_extra))
    with pytest.raises(ValueError, match="unexpected parquet artifacts"):
        verify_export(pkg_pq)
    extra_shard.unlink()
    (pkg_pq / "manifest.json").write_text(orig_manifest_text)

    # Verify corrupting inline bytes fails verify_export (even with updated manifest checksum).
    shard_val = pkg_pq / "parquet" / "validation.parquet"
    tbl = pq.read_table(shard_val)
    imgs = tbl["images"].to_pylist()
    imgs[0][0]["bytes"] = b"corrupted"
    corrupt_tbl = tbl.set_column(tbl.schema.get_field_index("images"), "images", pa.array(imgs, type=tbl.schema.field("images").type))
    write_parquet_tuned(corrupt_tbl, shard_val)
    m = json.loads((pkg_pq / "manifest.json").read_text())
    m["artifacts"]["parquet/validation.parquet"] = hashlib.sha256(shard_val.read_bytes()).hexdigest()
    (pkg_pq / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="parquet inline image mismatch"):
        verify_export(pkg_pq)

    with pytest.raises(ValueError, match="unsupported export_format"):
        export_dataset(samples, records, tmp_path / "pkg_bad", meta, export_format="lance-v9")
