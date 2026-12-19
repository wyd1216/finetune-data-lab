"""Atomicity and fail-closed torn-tail tests for storage.py."""
from __future__ import annotations

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from finetune_data_lab.storage import append_event, digest, read_events, read_json, write_json


def test_digest_matches_baseline_sha256_contract():
    value = {"z": [1, 2.5, "骨"], "a": {"k": True, "n": None}}
    expected = hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    assert digest(value) == expected


def test_concurrent_write_json_8_threads_x_10_iterations_has_zero_errors(tmp_path):
    target = tmp_path / "state.json"
    barrier = threading.Barrier(8)
    errors: list[Exception] = []

    def worker(tid: int) -> None:
        barrier.wait()
        for step in range(10):
            try:
                write_json(target, {"thread": tid, "step": step, "payload": "x" * 2048})
                data = read_json(target)
                assert set(data) == {"thread", "step", "payload"}
            except Exception as exc:  # pragma: no cover - test asserts empty
                errors.append(exc)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(8)))

    assert errors == []
    assert list(tmp_path.glob("*.tmp")) == []
    assert set(read_json(target)) == {"thread", "step", "payload"}


def test_failed_write_json_preserves_existing_file_and_cleans_temp(tmp_path):
    target = tmp_path / "checkpoint.json"
    write_json(target, {"ok": True})
    original = target.read_bytes()
    with pytest.raises(TypeError):
        write_json(target, {"bad": object()})
    assert target.read_bytes() == original
    assert list(tmp_path.glob("*.tmp")) == []


def test_read_events_fails_closed_on_torn_tail_without_mutating_file(tmp_path):
    log = tmp_path / "events.jsonl"
    append_event(log, {"a": 1})
    prefix = log.read_bytes()
    torn = prefix + b'{"b":2'
    log.write_bytes(torn)

    with pytest.raises(ValueError, match=f"byte offset {len(prefix)}"):
        read_events(log)
    # On-disk forensic evidence must stay completely intact.
    assert log.read_bytes() == torn

    recovered = read_events(log, repair=True)
    assert recovered == [{"a": 1}]
    assert log.read_bytes() == prefix
    assert list(tmp_path.glob("*.tmp")) == []


def test_read_events_handles_corrupt_final_line_with_newline(tmp_path):
    log = tmp_path / "events.jsonl"
    append_event(log, {"a": 1})
    prefix = log.read_bytes()
    corrupt = prefix + b"{not-json\n"
    log.write_bytes(corrupt)

    with pytest.raises(ValueError, match=f"byte offset {len(prefix)}"):
        read_events(log)
    assert log.read_bytes() == corrupt

    assert read_events(log, repair=True) == [{"a": 1}]
    assert log.read_bytes() == prefix


def test_read_events_torn_single_line_at_offset_zero(tmp_path):
    log = tmp_path / "single.jsonl"
    log.write_bytes(b'{"partial":')
    with pytest.raises(ValueError, match="byte offset 0"):
        read_events(log)
    assert log.read_bytes() == b'{"partial":'
    assert read_events(log, repair=True) == []
    assert log.read_bytes() == b""


def test_read_events_refuses_to_truncate_corrupt_committed_record(tmp_path):
    log = tmp_path / "middle.jsonl"
    raw = b'{"a":1}\n{bad\n{"c":3}\n'
    log.write_bytes(raw)
    for repair in (False, True):
        with pytest.raises(ValueError, match="byte offset 8"):
            read_events(log, repair=repair)
        assert log.read_bytes() == raw

    torn_after_bad = b'{"a":1}\n{bad\n{"c":'
    log.write_bytes(torn_after_bad)
    with pytest.raises(ValueError, match="byte offset 8"):
        read_events(log, repair=True)
    assert log.read_bytes() == torn_after_bad
