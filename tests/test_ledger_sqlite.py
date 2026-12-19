"""Tests for PR-3a SQLiteLedger, RFC 8785 JCS, fork safety, backup, hash chain, and M01-M10 semantic contracts."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import pytest

from finetune_data_lab import annotation_findings as pilot
from finetune_data_lab import codex_backend
from finetune_data_lab import collection_state, figure_gate, pipeline
from finetune_data_lab.codex_backend import CodexRunner
from finetune_data_lab.ledger_sqlite import (
    LedgerBudgetError,
    SQLiteLedger,
    _check_local_posix_filesystem,
    jcs_canonical_bytes,
    jcs_digest,
    reject_colocated_anchor,
)
from finetune_data_lab.models import Generation, Settings


def _spawn_reserve_worker(db_path: str, worker_id: int, tasks_per_worker: int) -> tuple[int, int, int]:
    """Top-level picklable worker for multiprocessing spawn stress test."""
    admitted = 0
    blocked = 0
    errors = 0
    ledger = SQLiteLedger(db_path, max_total_tokens=2_000_000)
    try:
        for i in range(tasks_per_worker):
            try:
                ledger.reserve(
                    role="generator",
                    request_hash=f"h-{worker_id}-{i}",
                    request_id=f"p-{worker_id}-{i}",
                    reserved_input_tokens=50_000,
                    reserved_output_tokens=0,
                    reserved_cost_usd=0.0,
                    require_cost_limit=False,
                )
                admitted += 1
            except LedgerBudgetError:
                blocked += 1
            except Exception:
                errors += 1
    finally:
        ledger.close()
    return admitted, blocked, errors


# --- RFC 8785 (JCS) Appendix B & Edge-Case Vectors ---


@pytest.mark.parametrize(
    "value,expected",
    [
        (333333333.33333329, b"333333333.3333333"),
        (1e30, b"1e+30"),
        (4.50, b"4.5"),
        (2e-3, b"0.002"),
        (0.000000000000000000000000001, b"1e-27"),
        (1e20, b"100000000000000000000"),
        (1e21, b"1e+21"),
        (1e-6, b"0.000001"),
        (1e-7, b"1e-7"),
        (0.0, b"0"),
        (-0.0, b"0"),
        (1.0, b"1"),
        (-0.002, b"-0.002"),
        ("a/b", b'"a/b"'),
        ("\b\t\n\f\r\"\\", b'"\\b\\t\\n\\f\\r\\"\\\\"'),
        ("\x01", b'"\\u0001"'),
    ],
)
def test_jcs_rfc8785_appendix_b_vectors(value, expected):
    assert jcs_canonical_bytes(value) == expected


def test_jcs_neg_zero_equals_zero_and_utf16_key_order():
    assert jcs_digest({"x": -0.0}) == jcs_digest({"x": 0})
    # U+1F600 (surrogate pair D83D DE00) MUST sort before U+E000 under UTF-16 code units,
    # whereas Unicode code point sort puts U+E000 first!
    obj = {"\ue000": 1, "\U0001f600": 2}
    canonical = jcs_canonical_bytes(obj).decode("utf-8")
    assert canonical == '{"\U0001f600":2,"\ue000":1}'


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), "\ud800"])
def test_jcs_rejects_nonfinite_and_lone_surrogates(bad):
    with pytest.raises(ValueError):
        jcs_canonical_bytes(bad)


def test_jcs_rejects_non_string_keys_and_unsupported_types():
    with pytest.raises(TypeError):
        jcs_canonical_bytes({1: "a"})
    with pytest.raises(TypeError):
        jcs_canonical_bytes({1, 2})


# --- SQLiteLedger Durability, Concurrency, Fork Safety, Backup & Hash Chain ---


def test_sqlite_ledger_pragmas_and_8_threads_concurrency(tmp_path):
    db = tmp_path / "ledger.db"
    ledger = SQLiteLedger(db, max_total_tokens=2_000_000)
    try:
        conn = ledger._conn()
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert int(conn.execute("PRAGMA synchronous").fetchone()[0]) == 2
        assert int(conn.execute("PRAGMA foreign_keys").fetchone()[0]) == 1

        def work(tid: int):
            adm = blk = err = 0
            for i in range(10):
                try:
                    ledger.reserve(
                        role="generator",
                        request_hash=f"th-{tid}-{i}",
                        request_id=f"th-{tid}-{i}",
                        reserved_input_tokens=50_000,
                        reserved_output_tokens=0,
                        reserved_cost_usd=0.0,
                        require_cost_limit=False,
                    )
                    adm += 1
                except LedgerBudgetError:
                    blk += 1
                except Exception:
                    err += 1
            return adm, blk, err

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(work, range(8)))
        admitted = sum(r[0] for r in results)
        blocked = sum(r[1] for r in results)
        errors = sum(r[2] for r in results)
        assert admitted == 40
        assert blocked == 40
        assert errors == 0
        summary = ledger.summary()
        assert summary["total_tokens"] == 2_000_000
        assert ledger.verify_chain()["valid"] is True
    finally:
        ledger.close()


def test_sqlite_ledger_4_spawn_processes_concurrency(tmp_path):
    db = tmp_path / "spawn_ledger.db"
    parent = SQLiteLedger(db, max_total_tokens=2_000_000)
    parent.close()

    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=4) as pool:
        results = pool.starmap(_spawn_reserve_worker, [(str(db), wid, 20) for wid in range(4)])
    assert sum(r[0] for r in results) == 40
    assert sum(r[1] for r in results) == 40
    assert sum(r[2] for r in results) == 0

    check = SQLiteLedger(db, max_total_tokens=2_000_000)
    try:
        assert check.summary()["total_tokens"] == 2_000_000
        assert check.verify_chain()["valid"] is True
    finally:
        check.close()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork unavailable")
def test_sqlite_ledger_fork_pid_guard_raises_runtime_error(tmp_path):
    db = tmp_path / "fork.db"
    ledger = SQLiteLedger(db, max_total_tokens=100_000)
    try:
        # Touch connection in parent before fork.
        ledger.summary()
        ctx = multiprocessing.get_context("fork")
        q = ctx.Queue()

        def child():
            try:
                ledger.summary()
            except RuntimeError as exc:
                q.put(("RuntimeError", str(exc)))
            else:
                q.put(("OK", ""))

        proc = ctx.Process(target=child)
        proc.start()
        proc.join(timeout=5)
        kind, msg = q.get(timeout=5)
        assert kind == "RuntimeError"
        assert "os.fork" in msg
    finally:
        ledger.close()


def test_sqlite_ledger_network_fs_guard_rejects_nfs_cifs(monkeypatch, tmp_path):
    real_exists = Path.exists
    real_read_text = Path.read_text
    fake_mount = f"server:/export {tmp_path.resolve()} nfs4 rw,relatime 0 0\n"

    monkeypatch.setattr(Path, "exists", lambda self: True if str(self) == "/proc/mounts" else real_exists(self))
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda self, *a, **kw: fake_mount if str(self) == "/proc/mounts" else real_read_text(self, *a, **kw),
    )
    with pytest.raises(RuntimeError, match="nfs4"):
        _check_local_posix_filesystem(tmp_path / "ledger.db")
    with pytest.raises(RuntimeError, match="nfs4"):
        SQLiteLedger(tmp_path / "ledger.db")


def test_sqlite_ledger_online_backup_preserves_uncheckpointed_wal(tmp_path):
    db = tmp_path / "run" / "ledger.db"
    backup_db = tmp_path / "backup" / "snapshot.db"
    ledger = SQLiteLedger(db, max_total_tokens=1_000_000)
    try:
        for i in range(25):
            ledger.reserve(
                role="generator",
                request_hash=f"b-{i}",
                request_id=f"b-{i}",
                reserved_input_tokens=100,
                reserved_output_tokens=10,
                reserved_cost_usd=0.001,
                max_cost_usd=10.0,
            )
        # Do NOT checkpoint before backup; online Connection.backup() must include WAL pages.
        ledger.backup(backup_db)
        head = ledger.summary()["head_hash"]
    finally:
        ledger.close()

    snap = sqlite3.connect(str(backup_db))
    try:
        assert snap.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert snap.execute("SELECT COUNT(*) FROM reservations").fetchone()[0] == 25
    finally:
        snap.close()

    snap_ledger = SQLiteLedger(backup_db)
    try:
        ver = snap_ledger.verify_chain(external_head_anchor=head)
        assert ver["valid"] is True
        assert ver["count"] == 25
    finally:
        snap_ledger.close()


def test_hash_chain_tamper_tail_truncation_and_colocated_anchor_rejection(tmp_path):
    run_dir = tmp_path / "run"
    anchor_dir = tmp_path / "external_anchor"
    anchor_dir.mkdir(parents=True)
    db = run_dir / "ledger.db"
    anchor_file = anchor_dir / "head.sha256"

    ledger = SQLiteLedger(db, max_total_tokens=1_000_000)
    for i in range(5):
        ledger.reserve(
            role="generator",
            request_hash=f"h-{i}",
            request_id=f"r-{i}",
            reserved_input_tokens=100,
            reserved_output_tokens=10,
            reserved_cost_usd=0.001,
            max_cost_usd=10.0,
        )
    head = ledger.summary()["head_hash"]
    anchor_file.write_text(head, encoding="utf-8")
    assert ledger.verify_chain(anchor_path=anchor_file)["valid"] is True
    ledger.close()

    # Co-located anchors (same dir, subdir, or symlink inside db_dir pointing outside) MUST be rejected.
    with pytest.raises(ValueError, match="co-located"):
        reject_colocated_anchor(db, run_dir / "head.sha256")
    with pytest.raises(ValueError, match="co-located"):
        reject_colocated_anchor(db, run_dir / "anchors" / "head.sha256")
    inside_symlink = run_dir / "outside_link.sha256"
    inside_symlink.symlink_to(anchor_file)
    with pytest.raises(ValueError, match="co-located"):
        reject_colocated_anchor(db, inside_symlink)

    # Simulate attacker deleting tail 2 rows on a copy (dropping append-only trigger).
    trunc_db = tmp_path / "trunc" / "ledger.db"
    trunc_db.parent.mkdir()
    shutil.copy2(db, trunc_db)
    raw = sqlite3.connect(str(trunc_db))
    raw.execute("DROP TRIGGER audit_events_no_delete")
    raw.execute("DELETE FROM audit_events WHERE seq > 3")
    raw.commit()
    raw.close()

    tl = SQLiteLedger(trunc_db)
    try:
        assert tl.verify_chain()["valid"] is True  # Without anchor, tail truncation looks consistent!
        res = tl.verify_chain(anchor_path=anchor_file)
        assert res["valid"] is False
        assert "head_anchor_mismatch" in res["reason"]
    finally:
        tl.close()

    # Simulate attacker mutating seq=1 payload.
    tamp_db = tmp_path / "tamp" / "ledger.db"
    tamp_db.parent.mkdir()
    shutil.copy2(db, tamp_db)
    raw = sqlite3.connect(str(tamp_db))
    raw.execute("DROP TRIGGER audit_events_no_update")
    row = raw.execute("SELECT payload_jcs FROM audit_events WHERE seq = 1").fetchone()[0]
    tampered = row.replace('"reserved_input_tokens":100', '"reserved_input_tokens":1')
    raw.execute("UPDATE audit_events SET payload_jcs = ? WHERE seq = 1", (tampered,))
    raw.commit()
    raw.close()

    tpl = SQLiteLedger(tamp_db)
    try:
        res = tpl.verify_chain()
        assert res["valid"] is False
        assert res["reason"] == "digest_mismatch_at_seq_1"
    finally:
        tpl.close()


# --- CodexRunner & annotation_findings SQLiteLedger integration ---


def test_codex_runner_with_sqlite_ledger_avoids_json_rewrites(monkeypatch, tmp_path):
    monkeypatch.setattr(codex_backend.shutil, "which", lambda exe: "/mock/bin/codex")
    monkeypatch.setattr(
        codex_backend.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout="codex-cli test\n", stderr=""),
    )

    class FakeProc:
        pid = 900001

        def __init__(self, command, **kwargs):
            self.output = Path(command[command.index("--output-last-message") + 1])
            self.returncode = 0

        def communicate(self, prompt=None, timeout=None):
            self.output.write_text(json.dumps({"relevant": False, "pairs": []}), encoding="utf-8")
            return json.dumps({"type": "turn.completed", "usage": {"input_tokens": 11, "output_tokens": 4}}) + "\n", ""

    monkeypatch.setattr(codex_backend.subprocess, "Popen", FakeProc)
    db = tmp_path / "codex.db"
    ledger = SQLiteLedger(db, max_model_calls=1, max_total_tokens=100)
    try:
        settings = Settings(backend="codex", max_model_calls=1, max_total_tokens=100, retries=0)
        runner = CodexRunner(settings, tmp_path / "run", sqlite_ledger=ledger)
        assert not runner.structured("generator", "sys", "req1", Generation).relevant
        assert not runner.structured("generator", "sys", "req1", Generation).relevant  # cache hit
        assert runner.stats["cache_hits"] == 1
        assert runner.stats["model_calls"] == 1
        assert runner.stats["input_tokens"] == 11
        assert runner.stats["output_tokens"] == 4
        assert runner.stats["total_tokens"] == 15
        assert runner.stats["global_ledger_summary"]["model_calls"] == 1
        assert not (tmp_path / "run" / "codex_usage.json").exists()
        with pytest.raises(Exception, match="invocation limit"):
            runner.structured("generator", "sys", "req2", Generation)
        assert ledger.verify_chain()["valid"] is True
    finally:
        ledger.close()


def test_annotation_findings_compare_shared_sqlite_ledger(monkeypatch, tmp_path):
    monkeypatch.setattr(codex_backend.shutil, "which", lambda exe: "/mock/bin/codex")
    monkeypatch.setattr(
        codex_backend.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout="codex-cli test\n", stderr=""),
    )

    class FakeProc:
        pid = 900002

        def __init__(self, command, **kwargs):
            self.output = Path(command[command.index("--output-last-message") + 1])
            self.returncode = 0

        def communicate(self, prompt=None, timeout=None):
            self.output.write_text(json.dumps({"sentences": []}), encoding="utf-8")
            return json.dumps({"type": "turn.completed", "usage": {"input_tokens": 50, "output_tokens": 10}}) + "\n", ""

    monkeypatch.setattr(codex_backend.subprocess, "Popen", FakeProc)

    from finetune_data_lab import chestxdet, findings_facts as language

    def fake_record(idx: int):
        row = {
            "file_name": f"img{idx}.png",
            "syms": ["Effusion"],
            "boxes": [[10, 5, 30, 80]],
            "polygons": [[[10, 5], [10, 5], [30, 5], [30, 80], [10, 80], [10, 5]]],
        }
        views = {
            cond: {**chestxdet.derive(row, 100, 100, cond), "status": "accepted"}
            for cond in language.CONDITIONS
        }
        return {
            "image": f"img{idx}.png",
            "comparison_selected": True,
            "views": views,
        }

    records = [fake_record(0), fake_record(1)]
    ledger = SQLiteLedger(tmp_path / "shared.db", max_total_tokens=pilot.TOKEN_LIMIT)
    try:
        obs = pilot.compare(tmp_path / "work", records, sqlite_ledger=ledger)
        assert len(obs) == 6
        assert all(item["usage"]["ledger_backend"] == "sqlite-wal-v1" for item in obs)
        # Slot-local receipts remain strictly scoped to the single attempt.
        for item in obs:
            usage = item["usage"]
            assert usage["model_calls"] == 1
            assert usage["input_tokens"] == 50
            assert usage["output_tokens"] == 10
            assert usage["total_tokens"] == 60
            assert len(usage["attempts"]) == 1
            assert "global_ledger_summary" not in usage
            assert isinstance(item["global_ledger_summary"], dict)
            view = next(r["views"][item["condition"]] for r in records if r["image"] == item["image"])
            pilot._verify_attempt(item, view)
        assert ledger.summary()["model_calls"] == 6
        assert ledger.summary()["total_tokens"] == 360
        assert ledger.verify_chain()["valid"] is True
    finally:
        ledger.close()


def test_sqlite_ledger_reconcile_flags_cost_over_reservation_within_token_bounds(tmp_path):
    db = tmp_path / "cost_over.db"
    with SQLiteLedger(db, max_model_calls=5, max_total_tokens=10_000, max_cost_usd=0.011) as sl:
        req_id = sl.reserve(
            role="generator",
            request_hash="h-cost-over",
            reserved_input_tokens=1000,
            reserved_output_tokens=128,
            reserved_cost_usd=0.011,
        )
        with pytest.raises(LedgerBudgetError, match="exceeded"):
            sl.reconcile(
                req_id,
                actual_input_tokens=1000,
                actual_output_tokens=10,
                actual_cost_usd=0.02,
            )
        summary = sl.summary()
        assert summary["cost_usd"] == pytest.approx(0.02, abs=1e-12)
        assert summary["accounting_violation"] is True
        with pytest.raises(LedgerBudgetError, match="prior"):
            sl.reserve(
                role="generator",
                request_hash="h-blocked",
                reserved_input_tokens=10,
                reserved_output_tokens=10,
                reserved_cost_usd=0.0001,
            )


def test_sqlite_ledger_reserve_never_loosens_persisted_caps_and_tightens_tolerance(tmp_path):
    db = tmp_path / "caps.db"
    with SQLiteLedger(db, max_model_calls=2, max_total_tokens=100, max_cost_usd=1.0) as sl:
        # Caller attempting to loosen persisted caps MUST be rejected.
        with pytest.raises(LedgerBudgetError, match="max_total_tokens"):
            sl.reserve(
                role="g",
                request_hash="h-tok",
                reserved_input_tokens=500,
                reserved_output_tokens=0,
                reserved_cost_usd=0.1,
                max_model_calls=99,
                max_total_tokens=999_999,
                max_cost_usd=999.0,
            )
        with pytest.raises(LedgerBudgetError, match="max_cost_usd"):
            sl.reserve(
                role="g",
                request_hash="h-cost",
                reserved_input_tokens=10,
                reserved_output_tokens=0,
                reserved_cost_usd=50.0,
                max_cost_usd=999.0,
            )
        # Caller CAN tighten below persisted cap.
        with pytest.raises(LedgerBudgetError, match="max_cost_usd"):
            sl.reserve(
                role="g",
                request_hash="h-tight",
                reserved_input_tokens=10,
                reserved_output_tokens=0,
                reserved_cost_usd=0.5,
                max_cost_usd=0.25,
            )
        sl.reserve(
            role="g",
            request_hash="h1",
            reserved_input_tokens=10,
            reserved_output_tokens=0,
            reserved_cost_usd=0.1,
            max_model_calls=10,
        )
        sl.reserve(
            role="g",
            request_hash="h2",
            reserved_input_tokens=10,
            reserved_output_tokens=0,
            reserved_cost_usd=0.1,
            max_model_calls=10,
        )
        with pytest.raises(LedgerBudgetError, match="max_model_calls"):
            sl.reserve(
                role="g",
                request_hash="h3",
                reserved_input_tokens=10,
                reserved_output_tokens=0,
                reserved_cost_usd=0.1,
                max_model_calls=10,
            )
        assert sl.summary()["calls"] == 2
        with pytest.raises(ValueError):
            sl.reserve(
                role="g",
                request_hash="h-nan",
                reserved_input_tokens=1,
                reserved_output_tokens=0,
                reserved_cost_usd=0.0,
                max_cost_usd=float("nan"),
            )

    tiny_db = tmp_path / "tiny.db"
    with SQLiteLedger(tiny_db, max_cost_usd=1e-12) as tiny:
        with pytest.raises(LedgerBudgetError, match="max_cost_usd"):
            tiny.reserve(
                role="g",
                request_hash="h-tiny",
                reserved_input_tokens=1,
                reserved_output_tokens=0,
                reserved_cost_usd=2e-12,
            )


def test_annotation_findings_compare_respects_persisted_sqlite_caps(monkeypatch, tmp_path):
    monkeypatch.setattr(codex_backend.shutil, "which", lambda exe: "/mock/bin/codex")
    monkeypatch.setattr(
        codex_backend.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout="codex-cli test\n", stderr=""),
    )

    class FakeProc:
        pid = 900003

        def __init__(self, command, **kwargs):
            self.output = Path(command[command.index("--output-last-message") + 1])
            self.returncode = 0

        def communicate(self, prompt=None, timeout=None):
            self.output.write_text(json.dumps({"sentences": []}), encoding="utf-8")
            return json.dumps({"type": "turn.completed", "usage": {"input_tokens": 50, "output_tokens": 10}}) + "\n", ""

    monkeypatch.setattr(codex_backend.subprocess, "Popen", FakeProc)
    from finetune_data_lab import chestxdet, findings_facts as language

    def fake_record(idx: int):
        row = {
            "file_name": f"img{idx}.png",
            "syms": ["Effusion"],
            "boxes": [[10, 5, 30, 80]],
            "polygons": [[[10, 5], [10, 5], [30, 5], [30, 80], [10, 80], [10, 5]]],
        }
        views = {
            cond: {**chestxdet.derive(row, 100, 100, cond), "status": "accepted"}
            for cond in language.CONDITIONS
        }
        return {"image": f"img{idx}.png", "comparison_selected": True, "views": views}

    records = [fake_record(0), fake_record(1)]
    with SQLiteLedger(tmp_path / "capped.db", max_model_calls=2, max_total_tokens=2000) as sl:
        obs = pilot.compare(tmp_path / "work", records, sqlite_ledger=sl)
        assert len(obs) == 6
        assert sl.summary()["model_calls"] == 2
        assert sl.summary()["total_tokens"] == 120
        assert sum(1 for item in obs if item["status"] == "error") == 4
        # Error slots without reservations must report slot-local 0 calls / 0 tokens.
        for item in obs:
            if item["status"] == "error":
                assert item["usage"]["model_calls"] == 0
                assert item["usage"]["total_tokens"] == 0
                assert item["usage"]["input_tokens"] == 0
                assert item["usage"]["output_tokens"] == 0
                assert item["global_ledger_summary"]["model_calls"] == 2


def test_codex_unknown_usage_keeps_slot_input_tokens_consistent(monkeypatch, tmp_path):
    monkeypatch.setattr(codex_backend.shutil, "which", lambda exe: "/mock/bin/codex")
    monkeypatch.setattr(
        codex_backend.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout="codex-cli test\n", stderr=""),
    )

    class FakeNoUsageProc:
        pid = 900004

        def __init__(self, command, **kwargs):
            self.returncode = 1

        def communicate(self, prompt=None, timeout=None):
            return "", "boom"

    monkeypatch.setattr(codex_backend.subprocess, "Popen", FakeNoUsageProc)
    with SQLiteLedger(tmp_path / "unk.db", max_model_calls=3, max_total_tokens=100_000) as sl:
        settings = Settings(backend="codex", max_model_calls=3, max_total_tokens=100_000, retries=0, codex_unknown_usage_tokens=1024)
        runner = CodexRunner(settings, tmp_path / "slot1", sqlite_ledger=sl)
        with pytest.raises(Exception):
            runner.structured("generator", "sys", "req1", Generation)
        stats = runner.stats
        assert stats["model_calls"] == 1
        assert stats["input_tokens"] == 1024
        assert stats["output_tokens"] == 0
        assert stats["total_tokens"] == 1024
        assert stats["unknown_usage_attempts"] == 1


# --- M01-M10 Semantic vs Cosmetic Contract Mutation Tests ---


def _copy_minimal_pkg(src_pkg: Path, dest_root: Path) -> Path:
    pkg = dest_root / "finetune_data_lab"
    pkg.mkdir(parents=True)
    for name in (
        "__init__.py",
        "models.py",
        "storage.py",
        "ledger_sqlite.py",
        "case_evidence.py",
        "case_phase.py",
        "figure_gate.py",
        "collection_state.py",
        "entity_cohort.py",
        "sources.py",
        "network.py",
        "quality.py",
    ):
        src = src_pkg / name
        if src.exists():
            shutil.copy2(src, pkg / name)
    return pkg


def _probe_contracts(root: Path, mod_name: str) -> dict:
    script = r"""
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
mod_name = sys.argv[2]
sys.path.insert(0, str(root))
from finetune_data_lab import case_phase, collection_state, entity_cohort, figure_gate
from finetune_data_lab.ledger_sqlite import semantic_contract_v2
pkg = root / "finetune_data_lab"
if mod_name == "case_phase":
    out = semantic_contract_v2(
        contract_version=case_phase.CASE_PHASE_VERSION,
        rules={
            "patterns": case_phase._PATTERNS_V2,
            "citation_pattern": case_phase._CITATION_PATTERN,
            "whole_pretreatment_pattern": case_phase._WHOLE_PRETREATMENT.pattern,
            "policies": list(case_phase._POLICIES),
        },
        impl_paths=(pkg / "case_phase.py",),
    )
elif mod_name == "figure_gate":
    out = figure_gate.figure_gate_contract_v2()
elif mod_name == "collection_state":
    out = collection_state.collection_contract_v2()
elif mod_name == "entity_cohort":
    out = semantic_contract_v2(
        contract_version=entity_cohort.VERSION,
        rules={
            "rules": entity_cohort.RULES,
            "outside_pattern": entity_cohort._OUTSIDE.pattern,
            "other_pattern": entity_cohort._OTHER.pattern,
            "descriptors": sorted(entity_cohort._DESCRIPTORS),
        },
        impl_paths=(pkg / "entity_cohort.py",),
    )
else:
    raise ValueError(mod_name)
print(json.dumps(out))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, str(root), mod_name],
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    return json.loads(proc.stdout)


def test_m01_to_m10_semantic_contract_v2_mutation_matrix(tmp_path):
    src_pkg = Path(__file__).resolve().parent.parent / "src" / "finetune_data_lab"
    mutations = [
        # 5 Cosmetic mutations -> MUST NOT change semantic_contract_sha256
        ("M01_comment_edit", False, "case_phase", "case_phase.py", lambda s: s + "\n# Harmless comment\n"),
        (
            "M02_docstring_edit",
            False,
            "collection_state",
            "collection_state.py",
            lambda s: s.replace(
                '"""Task-independent identity for a paged run\'s invocation fingerprint."""',
                '"""Clarified docstring wording for paged run identity."""',
                1,
            ),
        ),
        ("M03_whitespace_case_evidence", False, "figure_gate", "case_evidence.py", lambda s: s + "\n\n\n"),
        (
            "M04_unrelated_helper",
            False,
            "case_phase",
            "case_phase.py",
            lambda s: s + "\ndef _harmless_helper(x: int) -> int:\n    return x + 1\n",
        ),
        (
            "M05_nonrule_error_msg",
            False,
            "collection_state",
            "collection_state.py",
            lambda s: s.replace(
                'raise ValueError(f"Invalid collection state {label}")',
                'raise ValueError(f"Invalid collection state integer for {label}")',
                1,
            ),
        ),
        # 5 Semantic mutations -> MUST change semantic_contract_sha256
        (
            "M06_regex_literal_edit",
            True,
            "case_phase",
            "case_phase.py",
            lambda s: s.replace(
                'r"\\bpre[\\s-]*(?:operative|treatment|intervention)\\b|\\bbefore\\s+(?:(?:the|a|an)\\s+)?(?:"',
                'r"\\bpre[\\s-]*(?:operative|treatment|intervention|op)\\b|\\bbefore\\s+(?:(?:the|a|an)\\s+)?(?:"',
                1,
            ),
        ),
        (
            "M07_constant_threshold_edit",
            True,
            "entity_cohort",
            "entity_cohort.py",
            lambda s: s.replace(
                r"\bsoft[ -]tissue\b[^.!?]{0,45}\borigin\b",
                r"\bsoft[ -]tissue\b[^.!?]{0,80}\borigin\b",
                1,
            ),
        ),
        (
            "M08_indirect_policy_semantic_edit",
            True,
            "case_phase",
            "case_phase.py",
            lambda s: s.replace(
                '_POLICIES = ("exclude_explicit_non_diagnostic", "strict_pre_treatment")',
                '_POLICIES = ("exclude_explicit_non_diagnostic", "strict_pre_treatment", "biopsy_only")',
                1,
            ),
        ),
        (
            "M09_global_pattern_edit",
            True,
            "figure_gate",
            "figure_gate.py",
            lambda s: s.replace(
                '"macroscopic_content": r"\\bmacroscop(?:y|ic(?:al(?:ly)?)?)\\b",',
                '"macroscopic_content": r"\\bmacroscop(?:y|ic(?:al(?:ly)?)?|ic_extra)\\b",',
                1,
            ),
        ),
        (
            "M10_rule_version_bump",
            True,
            "figure_gate",
            "figure_gate.py",
            lambda s: s.replace(
                'contract_version="whole-figure-radiology-2"',
                'contract_version="whole-figure-radiology-3"',
                1,
            ),
        ),
    ]

    base_root = tmp_path / "base"
    _copy_minimal_pkg(src_pkg, base_root)
    baselines = {mod: _probe_contracts(base_root, mod) for mod in {m[2] for m in mutations}}

    cosmetic_false_inv = 0
    semantic_caught = 0
    for mid, expect_change, mod, filename, mutator in mutations:
        mroot = tmp_path / mid
        pkg = _copy_minimal_pkg(src_pkg, mroot)
        target = pkg / filename
        before = target.read_text(encoding="utf-8")
        after = mutator(before)
        assert after != before, f"{mid} mutation was a no-op"
        target.write_text(after, encoding="utf-8")

        got = _probe_contracts(mroot, mod)
        sem_changed = got["semantic_contract_sha256"] != baselines[mod]["semantic_contract_sha256"]
        adv_changed = got["advisory_impl_sha256"] != baselines[mod]["advisory_impl_sha256"]
        assert adv_changed is True, f"{mid} should update advisory_impl_sha256"
        if not expect_change:
            if sem_changed:
                cosmetic_false_inv += 1
        else:
            if sem_changed:
                semantic_caught += 1
    assert cosmetic_false_inv == 0
    assert semantic_caught == 5


def test_v2_contract_helpers_preserve_v1_functions_untouched():
    v1_col = collection_state.implementation_fingerprint()
    v2_col = collection_state.collection_contract_v2(source_policy_version="public-sources-10")
    assert set(v1_col["files_sha256"]) == {"collection_state.py", "sources.py"}
    assert v2_col["contract_format"] == "semantic-contract-v2"
    assert len(v2_col["semantic_contract_sha256"]) == 64

    v1_fg = figure_gate.figure_gate_contract()
    v2_fg = figure_gate.figure_gate_contract_v2()
    assert v1_fg["rules_sha256"] == figure_gate.WHOLE_FIGURE_GATE_RULES_SHA256
    assert v2_fg["contract_version"] == "whole-figure-radiology-2"
    assert v2_fg["semantic_contract_sha256"] != v1_fg["rules_sha256"]

    settings = Settings(
        qa_contract="image-claims-2",
        figure_policy="whole-figure-radiology-1",
        sources={"enabled": ["pmc"], "pmc_pairing_mode": "single_case", "pmc_collection_mode": "paged"},
    )
    bundle = pipeline.pipeline_contracts_v2(settings)
    assert set(bundle) == {"collection_contract_v2", "figure_contract_v2", "phase_contract_v2"}
