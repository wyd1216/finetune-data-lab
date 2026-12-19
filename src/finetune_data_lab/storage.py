"""Small atomic checkpoints; no database or workflow server required."""
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                      separators=(",", ":")).encode()).hexdigest()


def _fsync_directory(directory: Path) -> None:
    if not hasattr(os, "O_RDONLY"):
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        fd = os.open(directory, flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            tmp_name = stream.name
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, path)
        tmp_name = None
        _fsync_directory(path.parent)
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def write_json(path: Path, value: Any) -> None:
    payload = (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write_bytes(path, payload)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def append_event(path: Path, event: dict) -> None:
    """Append and fsync one JSONL event; read_events fails closed on torn tails."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_events(path: Path, *, repair: bool = False) -> list[dict]:
    """Read checkpointed JSONL events without mutating the file unless repair=True.

    By default, any torn tail (missing trailing newline) or invalid JSON raises
    ``ValueError`` with the offending byte offset so on-disk forensic evidence
    remains untouched. With ``repair=True``, a torn/corrupt final record is
    removed atomically via unique temp file, fsync, replace, and directory
    fsync; corrupt earlier committed records still raise ``ValueError``.
    """
    if not path.exists():
        return []
    payload = path.read_bytes()
    if not payload:
        return []
    events: list[dict] = []
    # Split strictly on LF so stray CR bytes inside corrupt payloads stay scoped.
    lines = payload.split(b"\n")
    has_trailing_nl = payload.endswith(b"\n")
    records: list[tuple[int, int, bytes]] = []
    offset = 0
    last_idx = len(lines) - 1
    for idx, chunk in enumerate(lines):
        if idx == last_idx and has_trailing_nl:
            break
        end_offset = offset + len(chunk) + (1 if idx < last_idx else 0)
        if chunk.rstrip(b"\r"):
            records.append((offset, end_offset, chunk))
        offset = end_offset

    if not has_trailing_nl:
        torn_offset = payload.rfind(b"\n") + 1
        if not repair:
            raise ValueError(
                f"Torn event log tail at byte offset {torn_offset} in {path.name} "
                "(missing trailing newline; pass repair=True to recover valid prefix)"
            )
        # Validate every committed record before touching the file on disk.
        for rec_start, _rec_end, rec_bytes in records:
            if rec_start >= torn_offset:
                break
            try:
                events.append(json.loads(rec_bytes.rstrip(b"\r")))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"Corrupt committed event at byte offset {rec_start} in {path.name}"
                ) from exc
        _atomic_write_bytes(path, payload[:torn_offset])
        return events

    for idx, (rec_start, _rec_end, rec_bytes) in enumerate(records):
        try:
            events.append(json.loads(rec_bytes.rstrip(b"\r")))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            is_final = idx == len(records) - 1
            if is_final and repair:
                _atomic_write_bytes(path, payload[:rec_start])
                return events
            kind = "Corrupt event log tail" if is_final else "Corrupt committed event"
            raise ValueError(
                f"{kind} at byte offset {rec_start} in {path.name}"
                + ("; pass repair=True to recover valid prefix" if is_final else "")
            ) from exc
    return events


class RunLock:
    """OS advisory lock releases even when a process is interrupted."""
    def __init__(self, directory: Path):
        self.directory = directory
        self.stream = None

    def __enter__(self):
        import fcntl
        self.directory.mkdir(parents=True, exist_ok=True)
        self.stream = (self.directory / ".run.lock").open("a")
        try:
            fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.stream.close()
            raise ValueError("This run is already in use by another process") from None
        return self

    def __exit__(self, *args):
        import fcntl
        fcntl.flock(self.stream, fcntl.LOCK_UN)
        self.stream.close()
