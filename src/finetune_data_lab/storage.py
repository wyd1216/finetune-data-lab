"""Small atomic checkpoints; no database or workflow server required."""
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                      separators=(",", ":")).encode()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def append_event(path: Path, event: dict) -> None:
    """Only checkpointed events are reused; a final torn line is discarded."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    payload = path.read_bytes()
    # Repair only an uncommitted tail, not malformed committed records.
    if payload and not payload.endswith(b"\n"):
        end = payload.rfind(b"\n") + 1
        payload = payload[:end]
        path.write_bytes(payload)
    return [json.loads(line) for line in payload.splitlines() if line]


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
