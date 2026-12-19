"""Transactional SQLite WAL accounting ledger, RFC 8785 JCS digest, and v2 semantic contracts.

Pure stdlib module (sqlite3, hashlib, json, math, os) so no extra dependencies
or lockfile changes are required. Preserves legacy v1 storage.digest() intact.
"""
from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Sequence
import uuid

_NETWORK_FS_TYPES = frozenset({
    "nfs", "nfs4", "cifs", "smb", "smb3", "smbfs",
    "fuse.sshfs", "fuse.rclone", "ceph", "glusterfs", "lustre", "afpfs",
})
_CHECKPOINT_MODES = frozenset({"PASSIVE", "FULL", "RESTART", "TRUNCATE"})
_GENESIS_HASH = "0" * 64
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MOUNT_ESCAPE_RE = re.compile(r"\\([0-7]{3})")
_SCHEMA_VERSION = "sqlite-wal-v1"
_TRANSIENT_SQLITE_MARKERS = ("locked", "busy")


def _format_jcs_float(value: float) -> str:
    """Format a finite IEEE-754 float per RFC 8785 Section 3.2.2.3 (ECMAScript)."""
    if not math.isfinite(value):
        raise ValueError("Non-finite float is not allowed in RFC 8785 JCS")
    if value == 0.0:
        return "0"
    sign = "-" if value < 0.0 else ""
    raw = repr(abs(value))
    if "e" in raw or "E" in raw:
        mantissa, exp_str = raw.lower().split("e")
        exp = int(exp_str)
    else:
        mantissa, exp = raw, 0
    if "." in mantissa:
        int_part, frac_part = mantissa.split(".")
        digits = int_part + frac_part
        exp -= len(frac_part)
    else:
        digits = mantissa
    digits = digits.lstrip("0")
    if not digits:
        return "0"
    stripped = digits.rstrip("0")
    exp += len(digits) - len(stripped)
    s = stripped
    k = len(s)
    n = k + exp  # Decimal exponent position: value = int(s) * 10^(n - k)
    if k <= n <= 21:
        body = s + "0" * (n - k)
    elif 0 < n <= 21:
        body = s[:n] + "." + s[n:]
    elif -6 < n <= 0:
        body = "0." + "0" * (-n) + s
    else:
        e = n - 1
        exp_fmt = f"e+{e}" if e >= 0 else f"e{e}"
        body = (s if k == 1 else f"{s[0]}.{s[1:]}") + exp_fmt
    return sign + body


def _escape_jcs_string(value: str) -> str:
    """Serialize a Python str per RFC 8785 Section 3.2.2.2, rejecting lone surrogates."""
    out = ['"']
    for ch in value:
        code = ord(ch)
        if 0xD800 <= code <= 0xDFFF:
            raise ValueError("Lone Unicode surrogate is not allowed in RFC 8785 JCS")
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif code == 0x08:
            out.append("\\b")
        elif code == 0x09:
            out.append("\\t")
        elif code == 0x0A:
            out.append("\\n")
        elif code == 0x0C:
            out.append("\\f")
        elif code == 0x0D:
            out.append("\\r")
        elif code < 0x20:
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _jcs_encode(value: Any) -> str:
    if value is None:
        return "null"
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) is int:
        return str(value)
    if type(value) is float:
        return _format_jcs_float(value)
    if type(value) is str:
        return _escape_jcs_string(value)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_jcs_encode(item) for item in value) + "]"
    if isinstance(value, dict):
        items: list[tuple[bytes, str, Any]] = []
        for k, v in value.items():
            if type(k) is not str:
                raise TypeError(f"RFC 8785 object keys must be str, got {type(k).__name__}")
            escaped_key = _escape_jcs_string(k)
            items.append((k.encode("utf-16-be"), escaped_key, v))
        items.sort(key=lambda item: item[0])
        return "{" + ",".join(f"{ek}:{_jcs_encode(v)}" for _, ek, v in items) + "}"
    raise TypeError(f"Unsupported type for RFC 8785 JCS: {type(value).__name__}")


def jcs_canonical_bytes(value: Any) -> bytes:
    """Return RFC 8785 (JCS) canonical UTF-8 bytes for a JSON-compatible value."""
    return _jcs_encode(value).encode("utf-8")


def jcs_digest(value: Any) -> str:
    """Return SHA-256 hex digest of the RFC 8785 (JCS) canonical representation."""
    return hashlib.sha256(jcs_canonical_bytes(value)).hexdigest()


def semantic_contract_v2(
    *,
    contract_version: str,
    rules: dict[str, Any],
    upstream_semantic_sha256: dict[str, str] | str | None = None,
    impl_paths: Sequence[Path | str] | None = None,
    schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute a decoupled v2 semantic contract digest plus advisory impl digest.

    Cosmetic edits (comments, docstrings, whitespace, unrelated helpers) alter
    ``advisory_impl_sha256`` only, leaving ``semantic_contract_sha256`` stable.
    """
    if not isinstance(contract_version, str) or not contract_version.strip():
        raise ValueError("contract_version must be a non-empty string")
    if not isinstance(rules, dict):
        raise TypeError("rules must be a dict")
    payload: dict[str, Any] = {
        "contract_version": contract_version,
        "rules": rules,
        "upstream_semantic_sha256": upstream_semantic_sha256,
    }
    if schema is not None:
        payload["schema"] = schema
    semantic_sha = jcs_digest(payload)
    advisory_files: dict[str, str] = {}
    if impl_paths:
        for raw_path in impl_paths:
            path = Path(raw_path)
            advisory_files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        advisory_files = dict(sorted(advisory_files.items()))
    advisory_sha = jcs_digest(advisory_files) if advisory_files else None
    return {
        "contract_format": "semantic-contract-v2",
        "contract_version": contract_version,
        "canonicalization": "rfc8785-jcs-sha256",
        "semantic_contract_sha256": semantic_sha,
        "advisory_impl_sha256": advisory_sha,
        "advisory_files_sha256": advisory_files,
        "upstream_semantic_sha256": upstream_semantic_sha256,
    }


def _unescape_mount_path(raw: str) -> str:
    return _MOUNT_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 8)), raw)


def _check_local_posix_filesystem(path: Path) -> None:
    """Best-effort Linux /proc/mounts guard rejecting network filesystems for WAL."""
    mounts_file = Path("/proc/mounts")
    if not mounts_file.exists():
        return
    try:
        lines = mounts_file.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    target = str(path.resolve())
    best_len = -1
    best_fstype = ""
    best_mount = ""
    for line in lines:
        parts = line.split()
        if len(parts) < 3:
            continue
        mountpoint = _unescape_mount_path(parts[1])
        fstype = parts[2].lower()
        if target == mountpoint or target.startswith(mountpoint.rstrip("/") + "/") or mountpoint == "/":
            if len(mountpoint) > best_len:
                best_len = len(mountpoint)
                best_fstype = fstype
                best_mount = mountpoint
    if best_fstype in _NETWORK_FS_TYPES:
        raise RuntimeError(
            f"SQLite WAL ledger requires a local POSIX filesystem; refused '{best_fstype}' at {best_mount}"
        )


def reject_colocated_anchor(db_path: Path | str, anchor_path: Path | str) -> None:
    """Refuse storing an out-of-band head anchor inside the writable ledger directory."""
    db_abs = Path(os.path.normpath(os.path.abspath(os.fspath(db_path))))
    anchor_abs = Path(os.path.normpath(os.path.abspath(os.fspath(anchor_path))))
    db_resolved = Path(db_path).resolve()
    anchor_resolved = Path(anchor_path).resolve()
    if (
        anchor_resolved == db_resolved
        or anchor_resolved.parent.is_relative_to(db_resolved.parent)
        or anchor_abs == db_abs
        or anchor_abs.parent.is_relative_to(db_abs.parent)
        or anchor_abs.parent.is_relative_to(db_resolved.parent)
        or anchor_resolved.parent.is_relative_to(db_abs.parent)
    ):
        raise ValueError(
            "Out-of-band head anchor must not be co-located inside the SQLite ledger directory"
        )


def cost_tolerance(limit: float) -> float:
    """Relative IEEE-754 tolerance capped at 1e-12 USD for budget and reservation checks."""
    return min(1e-12, limit * 1e-9) if limit > 0 else 1e-12


def _tighten_cap(persisted: Any, caller: Any) -> Any:
    if persisted is None:
        return caller
    if caller is None:
        return persisted
    return min(persisted, caller)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _validate_nonneg_int(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _validate_nonneg_finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be a non-negative finite number")
    return float(value)


def _is_transient_sqlite_error(exc: sqlite3.OperationalError) -> bool:
    msg = str(exc).lower()
    return any(marker in msg for marker in _TRANSIENT_SQLITE_MARKERS)


class SQLiteLedger:
    """Thread-safe and multi-process-safe SQLite WAL budget and audit ledger.

    Enforces:
    - WAL mode (readback verified), synchronous=FULL, busy_timeout, foreign_keys=ON.
    - Explicit BEGIN IMMEDIATE / COMMIT / ROLLBACK transactions.
    - PID guard preventing accidental reuse across os.fork().
    - Local POSIX filesystem check (rejecting NFS/SMB/CIFS/SSHFS by default).
    - Append-only SHA-256 hash chain over JCS-encoded audit events with SQL triggers.
    - Idempotent Batch API request registration table.
    """

    def __init__(
        self,
        path: Path | str,
        *,
        max_model_calls: int | None = None,
        max_total_tokens: int | None = None,
        max_cost_usd: float | None = None,
        busy_timeout_ms: int = 5000,
        journal_size_limit: int = 67_108_864,
        checkpoint_interval: int = 0,
        allow_network_fs: bool = False,
    ):
        if busy_timeout_ms < 0:
            raise ValueError("busy_timeout_ms must be non-negative")
        if journal_size_limit < 0:
            raise ValueError("journal_size_limit must be non-negative")
        if checkpoint_interval < 0:
            raise ValueError("checkpoint_interval must be non-negative")
        if max_model_calls is not None and (type(max_model_calls) is not int or max_model_calls < 0):
            raise ValueError("max_model_calls must be a non-negative integer")
        if max_total_tokens is not None and (type(max_total_tokens) is not int or max_total_tokens < 0):
            raise ValueError("max_total_tokens must be a non-negative integer")
        if max_cost_usd is not None:
            _validate_nonneg_finite(max_cost_usd, "max_cost_usd")

        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not allow_network_fs:
            _check_local_posix_filesystem(self.path)

        self._owner_pid = os.getpid()
        self._busy_timeout_ms = busy_timeout_ms
        self._journal_size_limit = journal_size_limit
        self._checkpoint_interval = checkpoint_interval
        self._local = threading.local()
        self._conns: list[sqlite3.Connection] = []
        self._conns_lock = threading.Lock()
        self._mutation_count = 0
        self._mutation_lock = threading.Lock()
        self._closed = False

        self._init_schema(
            max_model_calls=max_model_calls,
            max_total_tokens=max_total_tokens,
            max_cost_usd=max_cost_usd,
        )

    def _check_pid(self) -> None:
        if os.getpid() != self._owner_pid:
            raise RuntimeError(
                "SQLiteLedger connection owner PID changed (os.fork detected); open a fresh SQLiteLedger in the child process"
            )
        if self._closed:
            raise RuntimeError("SQLiteLedger is closed")

    def _configure_connection(self, conn: sqlite3.Connection) -> None:
        timeout_s = max(0.5, self._busy_timeout_ms / 1000.0)
        deadline = time.monotonic() + timeout_s
        # PRAGMA busy_timeout
        row = conn.execute(f"PRAGMA busy_timeout = {int(self._busy_timeout_ms)}").fetchone()
        if row is None or int(row[0]) != self._busy_timeout_ms:
            raise RuntimeError(f"Failed to configure SQLite busy_timeout={self._busy_timeout_ms}, got {row}")
        # PRAGMA journal_mode = WAL (may briefly contend during concurrent multi-process open)
        while True:
            try:
                row = conn.execute("PRAGMA journal_mode = WAL").fetchone()
                break
            except sqlite3.OperationalError as exc:
                if _is_transient_sqlite_error(exc) and time.monotonic() < deadline:
                    time.sleep(0.01)
                    continue
                raise
        if row is None or str(row[0]).lower() != "wal":
            raise RuntimeError(f"Failed to enable SQLite WAL journal mode, got {row}")
        # PRAGMA synchronous = FULL (readback == 2)
        conn.execute("PRAGMA synchronous = FULL")
        sync_row = conn.execute("PRAGMA synchronous").fetchone()
        if sync_row is None or int(sync_row[0]) != 2:
            raise RuntimeError(f"Failed to enforce SQLite synchronous=FULL (2), got {sync_row}")
        # PRAGMA foreign_keys = ON (readback == 1)
        conn.execute("PRAGMA foreign_keys = ON")
        fk_row = conn.execute("PRAGMA foreign_keys").fetchone()
        if fk_row is None or int(fk_row[0]) != 1:
            raise RuntimeError(f"Failed to enable SQLite foreign_keys=ON (1), got {fk_row}")
        # PRAGMA journal_size_limit
        jsl_row = conn.execute(f"PRAGMA journal_size_limit = {int(self._journal_size_limit)}").fetchone()
        if jsl_row is None or int(jsl_row[0]) != self._journal_size_limit:
            raise RuntimeError(
                f"Failed to set SQLite journal_size_limit={self._journal_size_limit}, got {jsl_row}"
            )

    def _conn(self) -> sqlite3.Connection:
        self._check_pid()
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            return conn
        timeout_s = max(1.0, self._busy_timeout_ms / 1000.0)
        conn = sqlite3.connect(
            str(self.path),
            timeout=timeout_s,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        try:
            self._configure_connection(conn)
        except Exception:
            conn.close()
            raise
        self._local.conn = conn
        with self._conns_lock:
            self._conns.append(conn)
        return conn

    @contextlib.contextmanager
    def _immediate_tx(self):
        conn = self._conn()
        deadline = time.monotonic() + max(1.0, self._busy_timeout_ms / 1000.0)
        while True:
            try:
                conn.execute("BEGIN IMMEDIATE")
                break
            except sqlite3.OperationalError as exc:
                if _is_transient_sqlite_error(exc) and time.monotonic() < deadline:
                    time.sleep(0.005)
                    continue
                raise
        try:
            yield conn
        except BaseException:
            try:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
            except sqlite3.OperationalError:
                pass
            raise
        else:
            conn.execute("COMMIT")
            self._maybe_checkpoint()

    def _maybe_checkpoint(self) -> None:
        if self._checkpoint_interval <= 0:
            return
        with self._mutation_lock:
            self._mutation_count += 1
            should_run = (self._mutation_count % self._checkpoint_interval) == 0
        if should_run:
            try:
                self.checkpoint("PASSIVE")
            except sqlite3.OperationalError:
                pass

    def _init_schema(
        self,
        *,
        max_model_calls: int | None,
        max_total_tokens: int | None,
        max_cost_usd: float | None,
    ) -> None:
        ddl_statements = (
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS reservations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT NOT NULL UNIQUE,
                role TEXT NOT NULL,
                request_hash TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('reserved', 'reconciled', 'released')),
                reserved_input_tokens INTEGER NOT NULL CHECK (reserved_input_tokens >= 0),
                reserved_output_tokens INTEGER NOT NULL CHECK (reserved_output_tokens >= 0),
                reserved_cost_usd REAL NOT NULL CHECK (reserved_cost_usd >= 0),
                actual_input_tokens INTEGER CHECK (actual_input_tokens IS NULL OR actual_input_tokens >= 0),
                actual_output_tokens INTEGER CHECK (actual_output_tokens IS NULL OR actual_output_tokens >= 0),
                actual_cached_input_tokens INTEGER CHECK (actual_cached_input_tokens IS NULL OR actual_cached_input_tokens >= 0),
                actual_cache_write_tokens INTEGER CHECK (actual_cache_write_tokens IS NULL OR actual_cache_write_tokens >= 0),
                actual_cost_usd REAL CHECK (actual_cost_usd IS NULL OR actual_cost_usd >= 0),
                effective_input_tokens INTEGER NOT NULL CHECK (effective_input_tokens >= 0),
                effective_output_tokens INTEGER NOT NULL CHECK (effective_output_tokens >= 0),
                effective_cost_usd REAL NOT NULL CHECK (effective_cost_usd >= 0),
                effective_call INTEGER NOT NULL CHECK (effective_call IN (0, 1)),
                usage_json TEXT,
                usage_known INTEGER,
                provider_dialect TEXT,
                reason TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS audit_events (
                seq INTEGER PRIMARY KEY,
                prev_hash TEXT NOT NULL CHECK (length(prev_hash) = 64),
                payload_jcs TEXT NOT NULL,
                event_hash TEXT NOT NULL CHECK (length(event_hash) = 64),
                CHECK (seq >= 1)
            )
            """,
            """
            CREATE TRIGGER IF NOT EXISTS audit_events_no_update
            BEFORE UPDATE ON audit_events
            BEGIN
                SELECT RAISE(ABORT, 'audit_events is append-only');
            END
            """,
            """
            CREATE TRIGGER IF NOT EXISTS audit_events_no_delete
            BEFORE DELETE ON audit_events
            BEGIN
                SELECT RAISE(ABORT, 'audit_events is append-only');
            END
            """,
            """
            CREATE TABLE IF NOT EXISTS batch_requests (
                client_request_id TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                data_scope TEXT NOT NULL,
                payload_sha256 TEXT NOT NULL CHECK (length(payload_sha256) = 64),
                status TEXT NOT NULL CHECK (status IN ('pending', 'submitted', 'completed', 'failed')),
                provider_batch_id TEXT,
                response_json TEXT,
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """,
        )
        with self._immediate_tx() as conn:
            for stmt in ddl_statements:
                conn.execute(stmt)
            defaults = {
                "schema_version": _SCHEMA_VERSION,
                "max_model_calls": max_model_calls,
                "max_total_tokens": max_total_tokens,
                "max_cost_usd": float(max_cost_usd) if max_cost_usd is not None else None,
                "accounting_violation": False,
                "unknown_usage_attempts": 0,
                "cache_hits": 0,
            }
            existing = {
                row["key"]: json.loads(row["value_json"])
                for row in conn.execute("SELECT key, value_json FROM meta").fetchall()
            }
            if not existing:
                for k, v in defaults.items():
                    conn.execute(
                        "INSERT INTO meta (key, value_json) VALUES (?, ?)",
                        (k, jcs_canonical_bytes(v).decode("utf-8")),
                    )
            else:
                if existing.get("schema_version") != _SCHEMA_VERSION:
                    raise ValueError(
                        f"Unsupported SQLiteLedger schema version: {existing.get('schema_version')!r}"
                    )
                for key, supplied in (
                    ("max_model_calls", max_model_calls),
                    ("max_total_tokens", max_total_tokens),
                    ("max_cost_usd", float(max_cost_usd) if max_cost_usd is not None else None),
                ):
                    if supplied is not None and existing.get(key) is not None and existing[key] != supplied:
                        raise ValueError(
                            f"SQLiteLedger budget '{key}' ({supplied}) disagrees with persisted value ({existing[key]})"
                        )
                    if supplied is not None and existing.get(key) is None:
                        conn.execute(
                            "INSERT OR REPLACE INTO meta (key, value_json) VALUES (?, ?)",
                            (key, jcs_canonical_bytes(supplied).decode("utf-8")),
                        )
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    @staticmethod
    def _get_meta(conn: sqlite3.Connection) -> dict[str, Any]:
        return {
            row["key"]: json.loads(row["value_json"])
            for row in conn.execute("SELECT key, value_json FROM meta").fetchall()
        }

    @staticmethod
    def _set_meta(conn: sqlite3.Connection, key: str, value: Any) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value_json) VALUES (?, ?)",
            (key, jcs_canonical_bytes(value).decode("utf-8")),
        )

    @staticmethod
    def _append_event(conn: sqlite3.Connection, event_type: str, payload: dict[str, Any]) -> str:
        head = conn.execute(
            "SELECT seq, event_hash FROM audit_events ORDER BY seq DESC LIMIT 1"
        ).fetchone()
        seq = 1 if head is None else int(head["seq"]) + 1
        prev_hash = _GENESIS_HASH if head is None else str(head["event_hash"])
        body = {"event_type": event_type, "timestamp": _utc_now_iso(), **payload}
        payload_jcs = jcs_canonical_bytes(body).decode("utf-8")
        event_hash = hashlib.sha256(f"{seq}:{prev_hash}:{payload_jcs}".encode("utf-8")).hexdigest()
        conn.execute(
            "INSERT INTO audit_events (seq, prev_hash, payload_jcs, event_hash) VALUES (?, ?, ?, ?)",
            (seq, prev_hash, payload_jcs, event_hash),
        )
        return event_hash

    @staticmethod
    def _totals(conn: sqlite3.Connection) -> dict[str, Any]:
        row = conn.execute(
            """
            SELECT
                COALESCE(SUM(effective_call), 0) AS calls,
                COALESCE(SUM(effective_input_tokens), 0) AS input_tokens,
                COALESCE(SUM(effective_output_tokens), 0) AS output_tokens,
                COALESCE(SUM(effective_cost_usd), 0.0) AS cost_usd,
                COALESCE(SUM(CASE WHEN status = 'reserved' THEN 1 ELSE 0 END), 0) AS pending
            FROM reservations
            """
        ).fetchone()
        inp = int(row["input_tokens"])
        out = int(row["output_tokens"])
        calls = int(row["calls"])
        return {
            "calls": calls,
            "model_calls": calls,
            "input_tokens": inp,
            "output_tokens": out,
            "total_tokens": inp + out,
            "cost_usd": float(row["cost_usd"]),
            "conservative_pending": int(row["pending"]),
        }

    def reserve(
        self,
        *,
        role: str,
        request_hash: str,
        reserved_input_tokens: int,
        reserved_output_tokens: int,
        reserved_cost_usd: float,
        request_id: str | None = None,
        provider_dialect: str | None = None,
        max_model_calls: int | None = None,
        max_total_tokens: int | None = None,
        max_cost_usd: float | None = None,
        require_cost_limit: bool = True,
        allow_token_overflow_on_zero_reservation: bool = False,
    ) -> str:
        """Atomically check budgets and persist a reservation in BEGIN IMMEDIATE."""
        inp = _validate_nonneg_int(reserved_input_tokens, "reserved_input_tokens")
        out = _validate_nonneg_int(reserved_output_tokens, "reserved_output_tokens")
        cost = _validate_nonneg_finite(reserved_cost_usd, "reserved_cost_usd")
        req_id = request_id or uuid.uuid4().hex
        if not isinstance(req_id, str) or not req_id.strip():
            raise ValueError("request_id must be a non-empty string")

        if max_model_calls is not None and (type(max_model_calls) is not int or max_model_calls < 0):
            raise ValueError("max_model_calls must be a non-negative integer")
        if max_total_tokens is not None and (type(max_total_tokens) is not int or max_total_tokens < 0):
            raise ValueError("max_total_tokens must be a non-negative integer")
        if max_cost_usd is not None:
            max_cost_usd = _validate_nonneg_finite(max_cost_usd, "max_cost_usd")

        with self._immediate_tx() as conn:
            meta = self._get_meta(conn)
            if meta.get("accounting_violation"):
                raise LedgerBudgetError(
                    "A prior provider usage report exceeded its configured reservation"
                )
            eff_max_calls = _tighten_cap(meta.get("max_model_calls"), max_model_calls)
            eff_max_tokens = _tighten_cap(meta.get("max_total_tokens"), max_total_tokens)
            eff_max_cost = _tighten_cap(meta.get("max_cost_usd"), max_cost_usd)
            if require_cost_limit and eff_max_cost is None:
                raise ValueError("Set a positive max_cost_usd before paid inference")
            totals = self._totals(conn)
            if eff_max_calls is not None and totals["calls"] >= eff_max_calls:
                raise LedgerBudgetError("max_model_calls reached")
            if eff_max_tokens is not None:
                if allow_token_overflow_on_zero_reservation and inp == 0 and out == 0:
                    if totals["total_tokens"] >= eff_max_tokens:
                        raise LedgerBudgetError("max_total_tokens reached")
                elif totals["total_tokens"] + inp + out > eff_max_tokens:
                    raise LedgerBudgetError("max_total_tokens cannot accommodate the next request reservation")
            if eff_max_cost is not None and totals["cost_usd"] + cost > eff_max_cost + cost_tolerance(eff_max_cost):
                raise LedgerBudgetError("max_cost_usd cannot accommodate the next request reservation")
            now = _utc_now_iso()
            try:
                conn.execute(
                    """
                    INSERT INTO reservations (
                        request_id, role, request_hash, status,
                        reserved_input_tokens, reserved_output_tokens, reserved_cost_usd,
                        effective_input_tokens, effective_output_tokens, effective_cost_usd,
                        effective_call, provider_dialect, created_at, updated_at
                    ) VALUES (?, ?, ?, 'reserved', ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                    """,
                    (req_id, role, request_hash, inp, out, cost, inp, out, cost, provider_dialect, now, now),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"Duplicate reservation request_id: {req_id}") from exc
            self._append_event(
                conn,
                "reserve",
                {
                    "request_id": req_id,
                    "role": role,
                    "request_hash": request_hash,
                    "reserved_input_tokens": inp,
                    "reserved_output_tokens": out,
                    "reserved_cost_usd": cost,
                    "provider_dialect": provider_dialect,
                },
            )
        return req_id

    def reconcile(
        self,
        request_id: str,
        *,
        actual_input_tokens: int,
        actual_output_tokens: int,
        actual_cost_usd: float,
        cached_input_tokens: int = 0,
        cache_write_tokens: int = 0,
        usage: dict[str, Any] | None = None,
        usage_known: bool = True,
        provider_dialect: str | None = None,
        reason: str | None = None,
        check_over_reservation: bool = True,
    ) -> dict[str, Any]:
        """Atomically reconcile a reserved request with reported usage and actual cost."""
        inp = _validate_nonneg_int(actual_input_tokens, "actual_input_tokens")
        out = _validate_nonneg_int(actual_output_tokens, "actual_output_tokens")
        cached = _validate_nonneg_int(cached_input_tokens, "cached_input_tokens")
        cache_write = _validate_nonneg_int(cache_write_tokens, "cache_write_tokens")
        cost = _validate_nonneg_finite(actual_cost_usd, "actual_cost_usd")

        over = False
        result: dict[str, Any]
        with self._immediate_tx() as conn:
            row = conn.execute(
                "SELECT * FROM reservations WHERE request_id = ?", (request_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown reservation request_id: {request_id}")
            if row["status"] != "reserved":
                raise ValueError(f"Reservation {request_id} is already {row['status']}")
            if check_over_reservation:
                reserved_cost = float(row["reserved_cost_usd"])
                over = (
                    inp > int(row["reserved_input_tokens"])
                    or out > int(row["reserved_output_tokens"])
                    or cost > reserved_cost + cost_tolerance(reserved_cost)
                )
            now = _utc_now_iso()
            usage_json = jcs_canonical_bytes(usage).decode("utf-8") if usage is not None else None
            conn.execute(
                """
                UPDATE reservations
                SET status = 'reconciled',
                    actual_input_tokens = ?,
                    actual_output_tokens = ?,
                    actual_cached_input_tokens = ?,
                    actual_cache_write_tokens = ?,
                    actual_cost_usd = ?,
                    effective_input_tokens = ?,
                    effective_output_tokens = ?,
                    effective_cost_usd = ?,
                    usage_json = ?,
                    usage_known = ?,
                    provider_dialect = COALESCE(?, provider_dialect),
                    reason = ?,
                    updated_at = ?
                WHERE request_id = ?
                """,
                (
                    inp,
                    out,
                    cached,
                    cache_write,
                    cost,
                    inp,
                    out,
                    cost,
                    usage_json,
                    1 if usage_known else 0,
                    provider_dialect,
                    reason,
                    now,
                    request_id,
                ),
            )
            if not usage_known:
                meta = self._get_meta(conn)
                self._set_meta(conn, "unknown_usage_attempts", int(meta.get("unknown_usage_attempts", 0)) + 1)
            if over:
                self._set_meta(conn, "accounting_violation", True)
            self._append_event(
                conn,
                "reconcile",
                {
                    "request_id": request_id,
                    "actual_input_tokens": inp,
                    "actual_output_tokens": out,
                    "cached_input_tokens": cached,
                    "cache_write_tokens": cache_write,
                    "actual_cost_usd": cost,
                    "usage_known": usage_known,
                    "over_reservation": over,
                    "provider_dialect": provider_dialect or row["provider_dialect"],
                    "reason": reason,
                },
            )
            updated = conn.execute(
                "SELECT * FROM reservations WHERE request_id = ?", (request_id,)
            ).fetchone()
            result = dict(updated)
            result["over_reservation"] = over
        if over:
            raise LedgerBudgetError(
                "Provider usage exceeded its configured token/cost reservation; further requests blocked"
            )
        return result

    def release(
        self,
        request_id: str,
        *,
        reason: str,
        release_call: bool = True,
    ) -> dict[str, Any]:
        """Release a confirmed-unused reservation (e.g. HTTP 429 or pre-send abort)."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("release reason must be a non-empty string")
        with self._immediate_tx() as conn:
            row = conn.execute(
                "SELECT * FROM reservations WHERE request_id = ?", (request_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown reservation request_id: {request_id}")
            if row["status"] != "reserved":
                raise ValueError(f"Reservation {request_id} is already {row['status']}")
            now = _utc_now_iso()
            conn.execute(
                """
                UPDATE reservations
                SET status = 'released',
                    effective_input_tokens = 0,
                    effective_output_tokens = 0,
                    effective_cost_usd = 0.0,
                    effective_call = ?,
                    reason = ?,
                    updated_at = ?
                WHERE request_id = ?
                """,
                (0 if release_call else 1, reason, now, request_id),
            )
            self._append_event(
                conn,
                "release",
                {
                    "request_id": request_id,
                    "reason": reason,
                    "release_call": release_call,
                    "released_cost_usd": float(row["reserved_cost_usd"]),
                },
            )
            return dict(
                conn.execute("SELECT * FROM reservations WHERE request_id = ?", (request_id,)).fetchone()
            )

    def increment_cache_hit(self, *, request_hash: str | None = None) -> int:
        with self._immediate_tx() as conn:
            meta = self._get_meta(conn)
            hits = int(meta.get("cache_hits", 0)) + 1
            self._set_meta(conn, "cache_hits", hits)
            self._append_event(conn, "cache_hit", {"request_hash": request_hash, "cache_hits": hits})
            return hits

    def record_event(self, event_type: str, payload: dict[str, Any]) -> str:
        """Append an arbitrary JCS-canonicalized event to the hash chain."""
        if not isinstance(event_type, str) or not event_type.strip():
            raise ValueError("event_type must be a non-empty string")
        with self._immediate_tx() as conn:
            return self._append_event(conn, event_type, payload)

    def register_batch_request(
        self,
        client_request_id: str,
        *,
        provider: str,
        data_scope: str,
        payload_sha256: str,
    ) -> tuple[bool, dict[str, Any]]:
        """Atomically register a Batch API request ID before submission for idempotency."""
        if not isinstance(client_request_id, str) or not client_request_id.strip():
            raise ValueError("client_request_id must be a non-empty string")
        if not _SHA256_RE.fullmatch(payload_sha256):
            raise ValueError("payload_sha256 must be a 64-char lowercase hex SHA-256")
        with self._immediate_tx() as conn:
            existing = conn.execute(
                "SELECT * FROM batch_requests WHERE client_request_id = ?",
                (client_request_id,),
            ).fetchone()
            if existing is not None:
                if (
                    existing["provider"] != provider
                    or existing["data_scope"] != data_scope
                    or existing["payload_sha256"] != payload_sha256
                ):
                    raise ValueError(
                        "client_request_id already registered with different provider, data_scope, or payload_sha256"
                    )
                return False, dict(existing)
            now = _utc_now_iso()
            conn.execute(
                """
                INSERT INTO batch_requests (
                    client_request_id, provider, data_scope, payload_sha256,
                    status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'pending', ?, ?)
                """,
                (client_request_id, provider, data_scope, payload_sha256, now, now),
            )
            self._append_event(
                conn,
                "batch_register",
                {
                    "client_request_id": client_request_id,
                    "provider": provider,
                    "data_scope": data_scope,
                    "payload_sha256": payload_sha256,
                },
            )
            row = conn.execute(
                "SELECT * FROM batch_requests WHERE client_request_id = ?",
                (client_request_id,),
            ).fetchone()
            return True, dict(row)

    def complete_batch_request(
        self,
        client_request_id: str,
        *,
        status: str,
        provider_batch_id: str | None = None,
        response: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> dict[str, Any]:
        if status not in ("submitted", "completed", "failed"):
            raise ValueError(f"Invalid batch completion status: {status!r}")
        with self._immediate_tx() as conn:
            existing = conn.execute(
                "SELECT * FROM batch_requests WHERE client_request_id = ?",
                (client_request_id,),
            ).fetchone()
            if existing is None:
                raise KeyError(f"Unknown batch client_request_id: {client_request_id}")
            now = _utc_now_iso()
            response_json = jcs_canonical_bytes(response).decode("utf-8") if response is not None else None
            conn.execute(
                """
                UPDATE batch_requests
                SET status = ?,
                    provider_batch_id = COALESCE(?, provider_batch_id),
                    response_json = COALESCE(?, response_json),
                    error_message = ?,
                    updated_at = ?
                WHERE client_request_id = ?
                """,
                (status, provider_batch_id, response_json, error_message, now, client_request_id),
            )
            self._append_event(
                conn,
                "batch_complete",
                {
                    "client_request_id": client_request_id,
                    "status": status,
                    "provider_batch_id": provider_batch_id,
                    "error_message": error_message,
                },
            )
            row = conn.execute(
                "SELECT * FROM batch_requests WHERE client_request_id = ?",
                (client_request_id,),
            ).fetchone()
            return dict(row)

    def get_batch_request(self, client_request_id: str) -> dict[str, Any] | None:
        conn = self._conn()
        row = conn.execute(
            "SELECT * FROM batch_requests WHERE client_request_id = ?", (client_request_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def get_reservation(self, request_id: str) -> dict[str, Any] | None:
        conn = self._conn()
        row = conn.execute(
            "SELECT * FROM reservations WHERE request_id = ?", (request_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def list_reservations(self, *, status: str | None = None) -> list[dict[str, Any]]:
        conn = self._conn()
        if status is None:
            rows = conn.execute("SELECT * FROM reservations ORDER BY id ASC").fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM reservations WHERE status = ? ORDER BY id ASC", (status,)
            ).fetchall()
        return [dict(r) for r in rows]

    def summary(self) -> dict[str, Any]:
        conn = self._conn()
        totals = self._totals(conn)
        meta = self._get_meta(conn)
        head = conn.execute(
            "SELECT seq, event_hash FROM audit_events ORDER BY seq DESC LIMIT 1"
        ).fetchone()
        return {
            **totals,
            "unknown_usage_attempts": int(meta.get("unknown_usage_attempts", 0)),
            "cache_hits": int(meta.get("cache_hits", 0)),
            "accounting_violation": bool(meta.get("accounting_violation", False)),
            "event_count": 0 if head is None else int(head["seq"]),
            "head_hash": _GENESIS_HASH if head is None else str(head["event_hash"]),
            "backend": _SCHEMA_VERSION,
        }

    def checkpoint(self, mode: str = "PASSIVE") -> tuple[int, int, int]:
        upper = mode.upper()
        if upper not in _CHECKPOINT_MODES:
            raise ValueError(f"Unsupported WAL checkpoint mode: {mode!r}")
        conn = self._conn()
        row = conn.execute(f"PRAGMA wal_checkpoint({upper})").fetchone()
        if row is None:
            return (0, 0, 0)
        return (int(row[0]), int(row[1]), int(row[2]))

    def backup(self, dest_path: Path | str) -> Path:
        """Create a consistent online snapshot via sqlite3 Connection.backup()."""
        dest = Path(dest_path).resolve()
        if dest == self.path:
            raise ValueError("Backup destination must differ from source ledger path")
        dest.parent.mkdir(parents=True, exist_ok=True)
        src = self._conn()
        dst = sqlite3.connect(str(dest))
        try:
            src.backup(dst)
        finally:
            dst.close()
        try:
            os.chmod(dest, 0o600)
        except OSError:
            pass
        return dest

    def verify_chain(
        self,
        external_head_anchor: str | None = None,
        *,
        anchor_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Verify the append-only JCS audit hash chain and optional out-of-band head anchor."""
        expected_anchor = external_head_anchor
        if anchor_path is not None:
            reject_colocated_anchor(self.path, anchor_path)
            file_anchor = Path(anchor_path).read_text(encoding="utf-8").strip()
            if expected_anchor is not None and expected_anchor != file_anchor:
                raise ValueError("Supplied external_head_anchor disagrees with anchor_path contents")
            expected_anchor = file_anchor
        if expected_anchor is not None and not _SHA256_RE.fullmatch(expected_anchor):
            raise ValueError("external_head_anchor must be a 64-char lowercase hex SHA-256")

        conn = self._conn()
        rows = conn.execute(
            "SELECT seq, prev_hash, payload_jcs, event_hash FROM audit_events ORDER BY seq ASC"
        ).fetchall()
        expected_prev = _GENESIS_HASH
        count = 0
        for row in rows:
            seq = int(row["seq"])
            count += 1
            if seq != count:
                return {
                    "valid": False,
                    "reason": f"seq_gap_at_{seq}_expected_{count}",
                    "count": count,
                    "seq": seq,
                    "head_hash": expected_prev,
                }
            prev_hash = str(row["prev_hash"])
            if prev_hash != expected_prev:
                return {
                    "valid": False,
                    "reason": f"prev_hash_mismatch_at_seq_{seq}",
                    "count": count,
                    "seq": seq,
                    "head_hash": expected_prev,
                }
            payload_jcs = str(row["payload_jcs"])
            try:
                parsed = json.loads(payload_jcs)
                recanon = jcs_canonical_bytes(parsed).decode("utf-8")
            except (ValueError, TypeError):
                return {
                    "valid": False,
                    "reason": f"invalid_jcs_payload_at_seq_{seq}",
                    "count": count,
                    "seq": seq,
                    "head_hash": expected_prev,
                }
            if recanon != payload_jcs:
                return {
                    "valid": False,
                    "reason": f"noncanonical_payload_at_seq_{seq}",
                    "count": count,
                    "seq": seq,
                    "head_hash": expected_prev,
                }
            computed = hashlib.sha256(f"{seq}:{prev_hash}:{payload_jcs}".encode("utf-8")).hexdigest()
            event_hash = str(row["event_hash"])
            if event_hash != computed:
                return {
                    "valid": False,
                    "reason": f"digest_mismatch_at_seq_{seq}",
                    "count": count,
                    "seq": seq,
                    "head_hash": expected_prev,
                }
            expected_prev = event_hash
        if expected_anchor is not None and expected_prev != expected_anchor:
            return {
                "valid": False,
                "reason": f"head_anchor_mismatch(got={expected_prev[:12]},exp={expected_anchor[:12]})",
                "count": count,
                "seq": count or None,
                "head_hash": expected_prev,
            }
        return {
            "valid": True,
            "reason": "ok",
            "count": count,
            "seq": count or None,
            "head_hash": expected_prev,
        }

    def close(self) -> None:
        if os.getpid() != self._owner_pid:
            self._closed = True
            return
        with self._conns_lock:
            conns, self._conns = self._conns, []
            self._closed = True
        for conn in conns:
            try:
                conn.close()
            except sqlite3.Error:
                pass
        self._local = threading.local()

    def __enter__(self) -> "SQLiteLedger":
        return self

    def __exit__(self, *_) -> None:
        self.close()


class LedgerBudgetError(RuntimeError):
    """Raised when SQLiteLedger blocks a request or detects usage over reservation."""
