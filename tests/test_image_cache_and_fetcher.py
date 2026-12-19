"""Synthetic tests for image_cache, parallel quality/export paths, network (#26), and sources (#27)."""
from __future__ import annotations

import email.utils
import gzip
import hashlib
import io
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import pyarrow as pa
import pytest
from PIL import Image

from finetune_data_lab import export as export_mod
from finetune_data_lab import quality as quality_mod
from finetune_data_lab.demo import FixtureRunner, collect_fixture
from finetune_data_lab.export import _hash_artifacts, _trl_from_rows, publish_dataset, verify_export
from finetune_data_lab.image_cache import (
    ImageInspectionCache,
    current_cache,
    disable_inspection_cache,
    inspection_cache,
    key_for,
)
from finetune_data_lab.models import AcceptedSample, EvidenceRecord, ImageRef, Judgment, QA, Settings, SourcesConfig, TaskSpec
from finetune_data_lab.network import DownloadLimit, FetchError, Fetcher
from finetune_data_lab.pipeline import build
from finetune_data_lab.quality import _connected_components, group_and_split, inspect_image, normalize_records
from finetune_data_lab.sources import collect_sources

HF_URL = "https://huggingface.co/datasets/synthetic/file.json"
ARCHIVE_URL = "https://ndownloader.figshare.com/files/50653575"


def _make_png(path: Path, color: tuple[int, int, int] = (10, 20, 30), size: tuple[int, int] = (16, 16)) -> ImageRef:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")
    return ImageRef(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def _make_gray16_png(path: Path, value: int = 1000, size: tuple[int, int] = (8, 8)) -> ImageRef:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0]), value, dtype=np.uint16)
    Image.fromarray(arr).save(path, format="PNG")
    return ImageRef(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def _make_record(record_id: str, ref: ImageRef, *, split: str | None = "train", evidence: str = "Chest radiograph finding.") -> EvidenceRecord:
    return EvidenceRecord(
        id=record_id,
        source="huggingface",
        source_id=record_id,
        url="https://huggingface.co/datasets/synthetic/demo",
        license="cc-by-4.0",
        evidence=evidence,
        images=[ref],
        group_id=record_id,
        split=split,
        metadata={"original_split": split} if split is not None else {},
    )


def _png_bytes(color: tuple[int, int, int] = (40, 50, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="PNG")
    return buf.getvalue()


def _fetcher(tmp_path: Path, handler, *, limit: int = 100_000, retries: int = 0, resolver=None, sleep=None) -> Fetcher:
    return Fetcher(
        tmp_path / "cache",
        limit,
        retries=retries,
        transport=httpx.MockTransport(handler),
        resolver=resolver or (lambda host: ["8.8.8.8"]),
        min_interval=0,
        sleep=sleep or (lambda seconds: None),
    )


# ---------------------------------------------------------------------------
# 1. image_cache.py + pipeline integration
# ---------------------------------------------------------------------------

def test_inspection_cache_deduplicates_decodes_across_pipeline(tmp_path, monkeypatch):
    ref = _make_png(tmp_path / "img.png", (12, 34, 56))

    calls = 0
    real_decode = quality_mod.inspect_image_bytes

    def counting_decode(raw, expected_sha256=None):
        nonlocal calls
        calls += 1
        return real_decode(raw, expected_sha256)

    monkeypatch.setattr(quality_mod, "inspect_image_bytes", counting_decode)
    with inspection_cache() as cache:
        inspect_image(ref.path, ref.sha256)
        inspect_image(ref.path, ref.sha256)
        inspect_image(ref.path, ref.sha256)
        assert calls == 1
        assert cache.misses == 1
        assert cache.hits == 2

    # Pipeline normalization + benchmark exclusion + group_and_split decode once (3 -> 1)
    fixture_records = collect_fixture(None, None, tmp_path / "fixture")[0]
    calls = 0
    cfg = Settings(backend="openai", cleaner="builtin")
    # Run normalization + partition directly through build() and isolate verify_export
    real_verify = export_mod.verify_export
    verify_calls = 0

    def spy_verify(output):
        nonlocal verify_calls, calls
        before = calls
        verify_calls += 1
        result = real_verify(output)
        assert calls - before >= len(fixture_records)
        return result

    monkeypatch.setattr("finetune_data_lab.pipeline.verify_export", spy_verify)
    monkeypatch.setattr("finetune_data_lab.export.verify_export", spy_verify)
    result = build(
        "Synthetic cache pipeline test",
        cfg,
        tmp_path / "run",
        collector=lambda *_: (fixture_records, []),
        runner=FixtureRunner(),
        validation_mode="fixture",
        overrides={"target_count": len(fixture_records)},
    )
    assert result["accepted_count"] == len(fixture_records)
    assert verify_calls == 1
    # Verify cold decode happened inside verify_export as well as single decode in normalization+partition.
    # Total = 1 (normalize+partition) + 1 (publish_dataset group_and_split) + 1 (verify_export cold) = 3 * N.
    assert calls == 3 * len(fixture_records)


def test_inspection_cache_invalidation_validation_copy_eviction_and_nesting(tmp_path):
    path = tmp_path / "sample.png"
    ref1 = _make_png(path, (1, 2, 3), (8, 8))

    with pytest.raises(ValueError):
        ImageInspectionCache(0)
    with pytest.raises(ValueError):
        ImageInspectionCache(-3)
    with pytest.raises(ValueError):
        ImageInspectionCache(True)  # type: ignore[arg-type]

    with inspection_cache(maxsize=2) as cache:
        info1 = inspect_image(path, ref1.sha256)
        # Shallow copy isolation: mutating caller dict must not poison cache.
        info1["sha256"] = "0" * 64
        info1_again = inspect_image(path, ref1.sha256)
        assert info1_again["sha256"] == ref1.sha256

        # Hash mismatch on hit raises ValueError.
        with pytest.raises(ValueError, match="image hash mismatch"):
            inspect_image(path, "f" * 64)

        # Size/content change invalidates entry.
        ref2 = _make_png(path, (9, 8, 7), (12, 12))
        assert ref2.sha256 != ref1.sha256
        info2 = inspect_image(path, ref2.sha256)
        assert info2["sha256"] == ref2.sha256
        assert info2["width"] == 12

        # mtime_ns change invalidates even when content is unchanged.
        st = os.stat(path)
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        old_misses = cache.misses
        inspect_image(path, ref2.sha256)
        assert cache.misses == old_misses + 1

        # Hash mismatch on miss raises ValueError and must NOT cache.
        p_miss = tmp_path / "miss.png"
        _make_png(p_miss, (200, 100, 50))
        with pytest.raises(ValueError, match="image hash mismatch"):
            inspect_image(p_miss, "a" * 64)
        assert key_for(p_miss) not in cache

        # Exceptions are never cached.
        bad = tmp_path / "corrupt.png"
        bad.write_bytes(b"not a real png")
        before_len = len(cache)
        with pytest.raises(OSError):
            inspect_image(bad)
        with pytest.raises(OSError):
            inspect_image(bad)
        assert len(cache) == before_len

        # LRU eviction obeys maxsize=2.
        pa_img = tmp_path / "a.png"
        pb_img = tmp_path / "b.png"
        pc_img = tmp_path / "c.png"
        _make_png(pa_img, (1, 1, 1))
        _make_png(pb_img, (2, 2, 2))
        _make_png(pc_img, (3, 3, 3))
        cache.clear()
        inspect_image(pa_img)
        inspect_image(pb_img)
        inspect_image(pa_img)  # promote a; b is LRU
        inspect_image(pc_img)  # evict b
        assert len(cache) == 2
        assert key_for(pa_img) in cache
        assert key_for(pc_img) in cache
        assert key_for(pb_img) not in cache

        # Nested inspection_cache & disable_inspection_cache restore outer cache.
        outer = current_cache()
        with inspection_cache(maxsize=5) as inner:
            assert current_cache() is inner and inner is not outer
            with disable_inspection_cache():
                assert current_cache() is None
            assert current_cache() is inner
        assert current_cache() is outer
    assert current_cache() is None


def test_inspection_cache_thread_safety(tmp_path):
    refs = [_make_png(tmp_path / f"t-{i}.png", (i, i * 2 % 255, 42)) for i in range(12)]
    cache = ImageInspectionCache(maxsize=8)
    errors: list[Exception] = []

    def worker(tid: int) -> None:
        try:
            for step in range(40):
                ref = refs[(tid + step) % len(refs)]
                key = key_for(ref.path)
                val = {"sha256": ref.sha256, "tid": tid, "step": step}
                cache.put(key, val)
                got = cache.get(key, expected_sha256=ref.sha256)
                if got is not None:
                    got["sha256"] = "mutated"
        except Exception as exc:  # pragma: no cover - surfaced by assertion
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(cache) <= 8


def test_verify_export_stays_cold_inside_inspection_cache(tmp_path, monkeypatch):
    fixture = collect_fixture(None, None, tmp_path / "fixture")[0][0]
    sample = AcceptedSample(
        id="s1",
        evidence_id=fixture.id,
        split="train",
        images=fixture.images,
        qa=QA(question="What does the radiograph show?", answer="A synthetic box.",
              evidence_quote=fixture.evidence[:20], labels=["synthetic"]),
        judgment=Judgment(evidence_supported=True, visually_answerable=True, answer_consistent=True,
                          task_relevant=True, question_quality=5, reason="Synthetic fixture."),
    )
    meta = {
        "status": "complete",
        "target_count": 1,
        "accepted_count": 1,
        "shortfall": 0,
        "human_reviewed": False,
        "synthetic_answers": True,
        "automatically_evaluated": True,
    }
    pkg = tmp_path / "pkg"
    publish_dataset([sample], [fixture], pkg, meta)

    calls = 0
    real_decode = quality_mod.inspect_image_bytes

    def counting_decode(raw, expected_sha256=None):
        nonlocal calls
        calls += 1
        return real_decode(raw, expected_sha256)

    monkeypatch.setattr(quality_mod, "inspect_image_bytes", counting_decode)
    with inspection_cache() as outer:
        # Warm outer cache with the exported image first.
        exported_img = pkg / sample.images[0].path
        inspect_image(exported_img, sample.images[0].sha256)
        assert outer.misses == 1 and outer.hits == 0
        calls = 0
        verified = verify_export(pkg)
        assert verified["valid"] is True
        assert calls >= 1
        assert outer.hits == 0 and outer.misses == 1
        assert current_cache() is outer


# ---------------------------------------------------------------------------
# 2. Parallel >= 64 paths & native_gray16 key separation
# ---------------------------------------------------------------------------

def test_parallel_64_normalize_components_isolation_and_gray16_keys(tmp_path):
    records: list[EvidenceRecord] = []
    for i in range(65):
        ref = _make_png(tmp_path / f"img-{i:03d}.png", (i % 256, (i * 3) % 256, (i * 7) % 256), (12, 12))
        records.append(_make_record(f"rec-{i:03d}", ref, split="train" if i < 60 else "validation"))

    # Add 1 corrupt image in record 32 -> must be isolated without dropping the 65 valid records.
    bad_path = tmp_path / "bad.png"
    bad_path.write_bytes(b"\x89PNG\r\n\x1a\ncorrupted")
    bad_ref = ImageRef(path=str(bad_path), sha256=hashlib.sha256(bad_path.read_bytes()).hexdigest())
    mixed_records = list(records)
    mixed_records.insert(32, _make_record("rec-bad", bad_ref, split="train"))

    with inspection_cache() as cache:
        clean, rejected = normalize_records(mixed_records, "builtin")
        assert len(clean) == 65
        assert len(rejected) == 1
        assert rejected[0]["evidence_id"] == "rec-bad"
        assert len(cache) == 65
        assert key_for(bad_path) not in cache

        # Subsequent group_and_split reuses cached entries (zero uncached targets -> no spawn).
        with patch.object(quality_mod, "ProcessPoolExecutor", side_effect=AssertionError("should hit cache")):
            split_cached = group_and_split(clean)

    # Compare against uncached parallel _connected_components and exact order/hashes.
    comps_parallel, insp_parallel = _connected_components(clean)
    assert len(comps_parallel) == 65
    assert {r.id: r.split for r in split_cached} == {r.id: r.split for r in clean}
    for rec in clean:
        assert insp_parallel[rec.id] == rec.metadata["image_integrity"]

    # _connected_components with a bad image raises deterministically on the corrupt record.
    with pytest.raises(OSError):
        _connected_components(mixed_records)

    # native_gray16=True vs False key separation in cache.
    g_path = tmp_path / "gray16.png"
    g_ref = _make_gray16_png(g_path, value=2048)
    g_rec = _make_record("gray-rec", g_ref)
    with inspection_cache() as cache:
        _, insp_rgb = _connected_components([g_rec], native_gray16=False)
        _, insp_gray = _connected_components([g_rec], native_gray16=True)
        k_rgb = key_for(g_path, native_gray16=False)
        k_gray = key_for(g_path, native_gray16=True)
        assert k_rgb != k_gray
        assert k_rgb in cache and k_gray in cache
        assert insp_rgb["gray-rec"][0]["pixel_digest_version"] == "exif-rgb-v1"
        assert insp_gray["gray-rec"][0]["pixel_digest_version"] == "png-u16be-gray-v1"
        assert insp_rgb["gray-rec"][0]["pixel_sha256"] != insp_gray["gray-rec"][0]["pixel_sha256"]


def test_parallel_hash_artifacts_64_matches_sequential_and_propagates_error(tmp_path):
    actual: dict[str, Path] = {}
    expected: dict[str, str] = {}
    for i in range(68):
        p = tmp_path / f"f-{i:03d}.bin"
        data = f"artifact-{i}".encode()
        p.write_bytes(data)
        rel = f"dir/{p.name}"
        actual[rel] = p
        expected[rel] = hashlib.sha256(data).hexdigest()

    assert _hash_artifacts(actual) == expected

    actual["dir/missing.bin"] = tmp_path / "missing.bin"
    with pytest.raises(FileNotFoundError):
        _hash_artifacts(actual)


# ---------------------------------------------------------------------------
# 3. TRL unique-path decode deduplication in verify_export
# ---------------------------------------------------------------------------

def _publish_repeated_image_package(tmp_path: Path) -> Path:
    ref = _make_png(tmp_path / "shared.png", (30, 60, 90), (16, 16))
    rec = _make_record("rec-shared", ref, split="train", evidence="Frontal chest radiograph shows clear lungs with normal cardiac silhouette.")
    samples = [
        AcceptedSample(
            id=f"sample-{i}",
            evidence_id=rec.id,
            split="train",
            images=rec.images,
            qa=QA(
                question=f"Question number {i} about the lungs?",
                answer=f"Clear lungs observation {i}.",
                evidence_quote="clear lungs",
                labels=["synthetic"],
            ),
            judgment=Judgment(evidence_supported=True, visually_answerable=True, answer_consistent=True,
                              task_relevant=True, question_quality=5, reason="Synthetic."),
        )
        for i in range(3)
    ]
    meta = {
        "status": "complete",
        "target_count": 3,
        "accepted_count": 3,
        "shortfall": 0,
        "human_reviewed": False,
        "synthetic_answers": True,
        "automatically_evaluated": True,
    }
    pkg = tmp_path / "pkg_shared"
    publish_dataset(samples, [rec], pkg, meta)
    return pkg


def test_verify_export_trl_decodes_each_unique_path_once_and_catches_tampering(tmp_path, monkeypatch):
    pkg = _publish_repeated_image_package(tmp_path)

    decoded_indices: list[int] = []
    load_calls = 0

    class TrackingDataset:
        def __init__(self, inner):
            self._inner = inner
            self.data = inner.data

        def __len__(self):
            return len(self._inner)

        def __getitem__(self, idx):
            decoded_indices.append(idx)
            row = self._inner[idx]
            wrapped = []
            for img in row["images"]:
                real_load = img.load

                def tracked_load(_real=real_load):
                    nonlocal load_calls
                    load_calls += 1
                    return _real()

                img.load = tracked_load
                wrapped.append(img)
            return row | {"images": wrapped}

    real_trl = export_mod._trl_from_rows
    monkeypatch.setattr(export_mod, "_trl_from_rows", lambda out, rows: TrackingDataset(real_trl(out, rows)))

    verified = verify_export(pkg)
    assert verified["valid"] is True
    assert verified["images_loaded"] == 3
    assert decoded_indices == [0]
    assert load_calls == 1

    # Tampered Arrow path must raise ValueError.
    def bad_path_trl(out, rows):
        ds = real_trl(out, rows)
        col = ds.data["images"].to_pylist()
        col[1][0]["path"] = str(out / "images/wrong.png")
        table = ds.data.set_column(ds.data.schema.get_field_index("images"), "images", pa.array(col, type=ds.data.schema.field("images").type))
        ds._data = table
        return ds

    monkeypatch.setattr(export_mod, "_trl_from_rows", bad_path_trl)
    with pytest.raises(ValueError, match="TRL loader image path mismatch"):
        verify_export(pkg)

    # Inline bytes fail-safe must trigger decoding & image.load().
    inline_decoded: list[int] = []
    inline_loads = 0
    img_bytes = (pkg / json.loads((pkg / "trl/train.jsonl").read_text().splitlines()[0])["images"][0]).read_bytes()

    class InlineTrackingDataset:
        def __init__(self, inner):
            self._inner = inner
            self.data = inner.data

        def __len__(self):
            return len(self._inner)

        def __getitem__(self, idx):
            inline_decoded.append(idx)
            row = self._inner[idx]
            wrapped = []
            for img in row["images"]:
                real_load = img.load

                def tracked_load(_real=real_load):
                    nonlocal inline_loads
                    inline_loads += 1
                    return _real()

                img.load = tracked_load
                wrapped.append(img)
            return row | {"images": wrapped}

    def inline_bytes_trl(out, rows):
        ds = real_trl(out, rows)
        col = ds.data["images"].to_pylist()
        col[2][0] = {"bytes": img_bytes, "path": None}
        table = ds.data.set_column(ds.data.schema.get_field_index("images"), "images", pa.array(col, type=ds.data.schema.field("images").type))
        from datasets import Dataset
        return InlineTrackingDataset(Dataset(table, info=ds.info))

    monkeypatch.setattr(export_mod, "_trl_from_rows", inline_bytes_trl)
    assert verify_export(pkg)["valid"] is True
    assert inline_decoded == [0, 2]
    assert inline_loads == 2

    # Inline bytes paired with a mismatched non-None path must raise ValueError.
    def inline_mismatched_path_trl(out, rows):
        ds = real_trl(out, rows)
        col = ds.data["images"].to_pylist()
        col[2][0] = {"bytes": img_bytes, "path": str(out / "images/wrong.png")}
        table = ds.data.set_column(ds.data.schema.get_field_index("images"), "images", pa.array(col, type=ds.data.schema.field("images").type))
        from datasets import Dataset
        return Dataset(table, info=ds.info)

    monkeypatch.setattr(export_mod, "_trl_from_rows", inline_mismatched_path_trl)
    with pytest.raises(ValueError, match="TRL loader image path mismatch"):
        verify_export(pkg)

    # Image count mismatch must raise ValueError.
    def bad_count_trl(out, rows):
        ds = real_trl(out, rows)
        col = ds.data["images"].to_pylist()
        col[1] = []
        table = ds.data.set_column(ds.data.schema.get_field_index("images"), "images", pa.array(col, type=ds.data.schema.field("images").type))
        ds._data = table
        return ds

    monkeypatch.setattr(export_mod, "_trl_from_rows", bad_count_trl)
    with pytest.raises(ValueError, match="TRL loader image count mismatch"):
        verify_export(pkg)


# ---------------------------------------------------------------------------
# 4. network.py (#26)
# ---------------------------------------------------------------------------

def test_fetcher_cached_get_and_download_skip_live_dns(tmp_path):
    payload = b"cached-data"
    dest = tmp_path / "archive.zip"

    with _fetcher(tmp_path, lambda req: httpx.Response(200, content=payload)) as online:
        assert online.get(HF_URL) == payload
        assert online.download(ARCHIVE_URL, dest, max_bytes=100) == dest

    def fail_dns(host):
        raise OSError("DNS disabled offline")

    with _fetcher(tmp_path, lambda req: pytest.fail("must not hit network"), resolver=fail_dns) as offline:
        assert offline.get(HF_URL) == payload
        assert offline.download(ARCHIVE_URL, dest, max_bytes=100) == dest


def test_fetcher_corrupt_get_sidecar_raises_fetch_error(tmp_path):
    key = hashlib.sha256(HF_URL.encode()).hexdigest()
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / f"{key}.bin").write_bytes(b"ok")
    (cache / f"{key}.json").write_text("{not json")
    with _fetcher(tmp_path, lambda req: pytest.fail("must not hit network")) as client:
        with pytest.raises(FetchError, match="Invalid source cache receipt"):
            client.get(HF_URL)


@pytest.mark.parametrize("ip", ["224.0.0.1", "ff02::1"])
def test_fetcher_rejects_multicast_ips(tmp_path, ip):
    with _fetcher(tmp_path, lambda req: pytest.fail("must not connect"), resolver=lambda host: [ip]) as client:
        with pytest.raises(FetchError, match="non-public"):
            client.get(HF_URL)


def test_fetcher_retry_after_and_limits_and_jitter(tmp_path, monkeypatch):
    captured_limits: list[httpx.Limits] = []
    real_client = httpx.Client

    def spy_client(*args, **kwargs):
        captured_limits.append(kwargs["limits"])
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", spy_client)
    sleeps: list[float] = []
    attempts = 0
    future_date = email.utils.format_datetime(datetime.now(timezone.utc) + timedelta(seconds=12), usegmt=True)
    past_date = "Wed, 21 Oct 2015 07:28:00 GMT"

    def handler(req):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "3"})
        if attempts == 2:
            return httpx.Response(503, headers={"Retry-After": "9999"})
        if attempts == 3:
            return httpx.Response(429, headers={"Retry-After": future_date})
        if attempts == 4:
            return httpx.Response(503, headers={"Retry-After": past_date})
        if attempts == 5:
            return httpx.Response(500)
        return httpx.Response(200, content=b"ok")

    with _fetcher(tmp_path, handler, retries=5, sleep=sleeps.append) as client:
        assert client.get(HF_URL) == b"ok"

    assert captured_limits[0].max_connections == 8
    assert captured_limits[0].max_keepalive_connections == 4
    assert sleeps[0] == 3.0
    assert sleeps[1] == 30.0
    assert 0.0 < sleeps[2] <= 12.5
    assert sleeps[3] == 0.0
    assert 4.0 <= sleeps[4] <= 4.5  # attempt=4 -> base=min(16,4)=4 + bounded jitter <= 0.5


@pytest.mark.parametrize("raw,expected", [
    ("9" * 310, 30.0),
    ("9" * 5000, 30.0),
    ("0" * 4300 + "5", 5.0),
    ("0" * 5000, 0.0),
])
def test_fetcher_huge_retry_after_clamps_without_crash(tmp_path, raw, expected):
    assert Fetcher._retry_delay(0, raw) == expected

    for status in (429, 503):
        get_sleeps: list[float] = []
        dl_sleeps: list[float] = []
        get_calls = 0
        dl_calls = 0

        def get_handler(req):
            nonlocal get_calls
            get_calls += 1
            if get_calls == 1:
                return httpx.Response(status, headers={"Retry-After": raw})
            return httpx.Response(200, content=b"ok")

        def dl_handler(req):
            nonlocal dl_calls
            dl_calls += 1
            if dl_calls == 1:
                return httpx.Response(status, headers={"Retry-After": raw})
            return httpx.Response(200, content=b"dl")

        with _fetcher(tmp_path / f"get-{status}", get_handler, retries=1, sleep=get_sleeps.append) as client:
            assert client.get(HF_URL) == b"ok"
        assert get_sleeps == [expected]

        dest = tmp_path / f"dl-{status}" / "archive.bin"
        with _fetcher(tmp_path / f"dl-{status}", dl_handler, retries=1, sleep=dl_sleeps.append) as client:
            assert client.download(ARCHIVE_URL, dest, max_bytes=100) == dest
        assert dl_sleeps == [expected]


@pytest.mark.parametrize("suffix", [".bin", ".json"])
def test_fetcher_get_rejects_symlinked_cache_entry(tmp_path, suffix):
    key = hashlib.sha256(HF_URL.encode()).hexdigest()
    cache = tmp_path / "cache"
    cache.mkdir()
    target = tmp_path / f"outside{suffix}"
    target.write_bytes(b"ok" if suffix == ".bin" else b'{"sha256":"0","bytes":2}')
    (cache / f"{key}{suffix}").symlink_to(target)
    other = ".json" if suffix == ".bin" else ".bin"
    (cache / f"{key}{other}").write_bytes(b'{"sha256":"0","bytes":2}' if other == ".json" else b"ok")
    with _fetcher(tmp_path, lambda req: pytest.fail("must not hit network")) as client:
        with pytest.raises(FetchError, match="Invalid source cache receipt"):
            client.get(HF_URL)


def test_fetcher_opt_in_bounded_gzip_and_bomb_rejection(tmp_path):
    body = b'{"ok": true, "pad": "' + (b"a" * 500) + b'"}'
    gz_body = gzip.compress(body)
    assert len(gz_body) < len(body)
    seen_accept: list[str] = []

    def handler(req):
        seen_accept.append(req.headers.get("accept-encoding", ""))
        return httpx.Response(200, headers={"Content-Encoding": "gzip", "Content-Length": str(len(gz_body))}, content=gz_body)

    # Default accept_gzip=False preserves identity contract and rejects gzip.
    with _fetcher(tmp_path, handler, limit=10_000) as client:
        with pytest.raises(FetchError, match="identity encoding required"):
            client.get(HF_URL, max_bytes=10_000)
        assert seen_accept[-1] == "identity"

    # Opt-in accept_gzip=True succeeds and charges compressed wire bytes.
    with _fetcher(tmp_path / "opt", handler, limit=10_000) as client:
        parsed = client.json(HF_URL, max_bytes=10_000, accept_gzip=True)
        assert parsed == json.loads(body)
        assert seen_accept[-1] == "gzip"
        assert client.downloaded == len(gz_body)
        assert json.loads(client.ledger_path.read_text())["downloaded_bytes"] == len(gz_body)

    # Gzip bomb exceeding max_bytes decompressed is rejected via streaming iter_raw() while charging wire bytes.
    bomb_plain = b"Z" * 50_000
    bomb_gz = gzip.compress(bomb_plain)
    assert len(bomb_gz) < 1000
    class RawChunks(httpx.SyncByteStream):
        def __init__(self, data: bytes, chunk_size: int = 16):
            self._data = data
            self._chunk_size = chunk_size

        def __iter__(self):
            for offset in range(0, len(self._data), self._chunk_size):
                yield self._data[offset:offset + self._chunk_size]

    with _fetcher(tmp_path / "bomb", lambda req: httpx.Response(200, headers={"Content-Encoding": "gzip"}, stream=RawChunks(bomb_gz)), limit=10_000) as client:
        with pytest.raises(DownloadLimit, match="Decompressed response exceeds"):
            client.get(HF_URL, max_bytes=2000, accept_gzip=True)
        assert 0 < client.downloaded <= len(bomb_gz)
        assert json.loads(client.ledger_path.read_text())["downloaded_bytes"] == client.downloaded
        assert not list((tmp_path / "bomb/cache").glob("*.bin"))

    # Truncated gzip rejected with FetchError.
    trunc_gz = gz_body[:-4]
    with _fetcher(tmp_path / "trunc", lambda req: httpx.Response(200, headers={"Content-Encoding": "gzip"}, stream=httpx.ByteStream(trunc_gz)), limit=10_000) as client:
        with pytest.raises(FetchError, match="Truncated gzip"):
            client.get(HF_URL, max_bytes=10_000, accept_gzip=True)

    # Unsupported content encoding rejected.
    with _fetcher(tmp_path / "br", lambda req: httpx.Response(200, headers={"Content-Encoding": "br"}, content=b"x"), limit=10_000) as client:
        with pytest.raises(FetchError, match="Unsupported HTTP content encoding"):
            client.get(HF_URL, max_bytes=10_000, accept_gzip=True)

    # Concatenated multi-member gzip succeeds within max_bytes.
    multi_gz = gzip.compress(b"hello ") + gzip.compress(b"world")
    with _fetcher(tmp_path / "multi", lambda req: httpx.Response(200, headers={"Content-Encoding": "gzip"}, stream=RawChunks(multi_gz, 8)), limit=10_000) as client:
        assert client.get(HF_URL, max_bytes=100, accept_gzip=True) == b"hello world"


# ---------------------------------------------------------------------------
# 5. sources.py (#27)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_total", [None, True, -1, "5"])
def test_hf_malformed_rows_num_rows_total_and_duplicates_isolated(tmp_path, bad_total):
    img = _png_bytes()
    img_requests = 0

    def handler(req):
        nonlocal img_requests
        path = req.url.path
        if path == "/api/datasets":
            return httpx.Response(200, json=[{"id": "med/adv"}])
        if path == "/api/datasets/med/adv":
            return httpx.Response(200, json={"cardData": {"license": "cc-by-4.0"}})
        if path == "/splits":
            return httpx.Response(200, json={"splits": [
                {"config": "default", "split": "train"},
                {"config": "default", "split": "train"},  # duplicate (config, split)
                {"config": "default", "split": "validation"},
            ]})
        if path == "/rows":
            if req.url.params["split"] == "validation":
                return httpx.Response(200, json={"rows": "not-a-list"})
            return httpx.Response(200, json={
                "num_rows_total": bad_total,
                "rows": [
                    {"row_idx": 0, "row": None},
                    {"row_idx": 1, "row": ["bad"]},
                    {"row_idx": 2, "row": {"image": "https://huggingface.co/ok.png", "caption": "Chest radiograph normal."}},
                    {"row_idx": 2, "row": {"image": "https://huggingface.co/dup.png", "caption": "Chest radiograph duplicate."}},
                ],
            })
        if path == "/ok.png":
            img_requests += 1
            return httpx.Response(200, content=img)
        pytest.fail(f"unexpected download: {req.url}")

    task = TaskSpec(description="Chest radiograph QA", queries=["chest xray"])
    cfg = Settings(sources=SourcesConfig(enabled=["huggingface"], max_candidates=5, max_records=10, hf_max_rows_per_dataset=10))
    with _fetcher(tmp_path, handler, limit=1_000_000) as client:
        records, issues = collect_sources(task, cfg, tmp_path / "run", fetcher=client)

    assert len(records) == 1
    assert records[0].source_id == "med/adv/default/train/2"
    assert img_requests == 1
    reasons = [issue["reason"] for issue in issues]
    assert "duplicate_split" in reasons
    assert "duplicate_row_id" in reasons
    assert reasons.count("unsupported_or_invalid_row") == 2
    assert reasons.count("unsupported_structure") == 2  # invalid num_rows_total + non-list rows
    clean, rejected = normalize_records(records, "builtin")
    assert len(clean) == 1 and rejected == []


def test_pmc_duplicate_fig_id_isolated_before_media_download(tmp_path):
    img = _png_bytes((77, 88, 99))
    base = "https://pmc-oa-opendata.s3.amazonaws.com/PMC555.1/"
    digest = hashlib.md5(img).hexdigest()
    xml = b'''<?xml version="1.0"?>
    <article xmlns:xlink="http://www.w3.org/1999/xlink"><front><article-meta><permissions>
      <license xlink:href="https://creativecommons.org/licenses/by/4.0/"><license-p>CC BY</license-p></license>
    </permissions></article-meta></front><body>
      <fig id="F1"><caption><p>Chest radiograph first.</p></caption><graphic xlink:href="g1"/></fig>
      <fig id="F1"><caption><p>Chest radiograph duplicate.</p></caption><graphic xlink:href="g2"/></fig>
    </body></article>'''
    downloaded = []

    def handler(req):
        path = req.url.path
        if path.endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"idlist": ["555"]}})
        if path == "/":
            return httpx.Response(200, content=b"<ListBucketResult><CommonPrefixes><Prefix>PMC555.1/</Prefix></CommonPrefixes></ListBucketResult>")
        if path == "/metadata/PMC555.1.json":
            return httpx.Response(200, json={
                "pmcid": "PMC555", "license_code": "CC BY", "xml_url": base + "PMC555.1.xml",
                "media_urls": [base + "g1.png?md5=" + digest, base + "g2.png?md5=" + digest],
            })
        if path.endswith(".xml"):
            return httpx.Response(200, content=xml)
        downloaded.append(path)
        if path.endswith("g1.png"):
            return httpx.Response(200, content=img)
        pytest.fail(f"duplicate figure should not download media: {req.url}")

    task = TaskSpec(description="Chest radiograph QA", queries=["chest xray"])
    cfg = Settings(sources=SourcesConfig(enabled=["pmc"], max_candidates=5, max_records=10))
    with _fetcher(tmp_path, handler, limit=1_000_000) as client:
        records, issues = collect_sources(task, cfg, tmp_path / "run", fetcher=client)

    assert len(records) == 1
    assert downloaded == ["/PMC555.1/g1.png"]
    assert any(issue["reason"] == "duplicate_figure_id" for issue in issues)
    clean, rejected = normalize_records(records, "builtin")
    assert len(clean) == 1 and rejected == []


def test_collect_sources_deduplicates_cross_connector_record_ids(tmp_path, monkeypatch):
    from finetune_data_lab import sources

    ref = _make_png(tmp_path / "cross.png", (1, 2, 3))
    dup = _make_record("same-id", ref)
    other = _make_record("other-id", _make_png(tmp_path / "other.png", (4, 5, 6)))

    monkeypatch.setattr(sources, "_pmc_records", lambda *args: [dup])
    monkeypatch.setattr(sources, "_hf_records", lambda *args: [dup.model_copy(deep=True), other])
    cfg = Settings(sources=SourcesConfig(enabled=["pmc", "huggingface"], max_candidates=5, max_records=10))
    task = TaskSpec(description="Chest radiograph QA", queries=["chest xray"])
    with _fetcher(tmp_path, lambda req: pytest.fail("no network")) as client:
        records, issues = collect_sources(task, cfg, tmp_path / "run", fetcher=client)

    assert [r.id for r in records] == ["same-id", "other-id"]
    assert [i["reason"] for i in issues] == ["duplicate_record_id"]
    clean, rejected = normalize_records(records, "builtin")
    assert len(clean) == 2 and rejected == []
