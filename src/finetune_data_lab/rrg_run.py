"""Durable transfer reservations and verified RRG stage checkpoints."""

from contextlib import contextmanager
from pathlib import Path
import shutil
from threading import Lock
from time import monotonic

from .rrg import asset, file_sha, require
from .storage import append_event, digest, read_events, read_json, write_json


class TransferLimit(ValueError):
    """A transfer request would exceed the frozen run budget."""


def fetch_pinned_ranges(client, ledger, *, url, key, target, pin, cache, chunk_bytes):
    """Resume completed HTTP ranges. Only a file matching the publisher's hash is promoted."""
    require(chunk_bytes > 0, "Range size must be positive")
    size = pin["bytes"]
    cache.mkdir(parents=True, exist_ok=True)
    checkpoint = cache / "ranges.json"
    saved = read_json(checkpoint) if checkpoint.exists() else {}
    chunks = []
    for start in range(0, size, chunk_bytes):
        end = min(start + chunk_bytes, size) - 1
        length = end - start + 1
        key_range = f"{start}-{end}"
        chunk = cache / key_range
        chunks.append(chunk)
        if chunk.is_file() and chunk.stat().st_size == length and saved.get(key_range) == file_sha(chunk):
            continue
        headers = {"Range": f"bytes={key_range}", "Accept-Encoding": "identity"}
        with ledger.transfer(f"{key}@{key_range}", length) as consume:
            with client.stream("GET", url, headers=headers) as response:
                response.raise_for_status()
                require(response.status_code == 206 and response.headers.get("Content-Range") == f"bytes {key_range}/{size}"
                        and response.headers.get("Content-Encoding", "identity").lower() == "identity",
                        "Source did not return the exact unencoded HTTP range")
                if "Content-Length" in response.headers:
                    require(response.headers["Content-Length"] == str(length), "Inconsistent HTTP range length")
                body = bytearray()
                for block in response.iter_raw():
                    consume(len(block))
                    require(len(body) + len(block) <= length, "Source range exceeds requested length")
                    body.extend(block)
                require(len(body) == length, "Source returned an incomplete range")
        chunk.write_bytes(body)
        saved[key_range] = file_sha(chunk)
        write_json(checkpoint, saved)
    temporary = target.with_suffix(target.suffix + ".part")
    with temporary.open("wb") as stream:
        for chunk in chunks:
            with chunk.open("rb") as source:
                shutil.copyfileobj(source, stream)
    if temporary.stat().st_size != size or file_sha(temporary) != pin["sha256"]:
        temporary.unlink()
        checkpoint.unlink(missing_ok=True)
        raise ValueError("Assembled ranges do not match the published SHA-256")
    temporary.replace(target)


class TransferLedger:
    def __init__(self, directory, binding, *, max_requests, max_bytes):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.config = {"version": "rrg-transfer-1", "binding": digest(binding),
                       "max_requests": max_requests, "max_bytes": max_bytes}
        require(type(max_requests) is int and type(max_bytes) is int and max_requests > 0 and max_bytes > 0,
                "Transfer limits must be positive integers")
        config = self.directory / "limits.json"
        if config.exists():
            require(read_json(config) == self.config, "Frozen transfer limits or source selection changed")
        else:
            write_json(config, self.config)
        self.events = self.directory / "requests.jsonl"
        self.lock = Lock()
        self.attempts, self.total_charged = {}, 0
        for event in read_events(self.events):
            n = event["number"]
            if event["event"] == "reserve":
                require(n == len(self.attempts) and 0 < event["bytes"] <= max_bytes,
                        "Invalid transfer reservation history")
                self.attempts[n] = [event["bytes"], None]
                self.total_charged += event["bytes"]
            else:
                require(event["event"] == "complete" and n in self.attempts, "Invalid transfer completion history")
                reserved, previous = self.attempts[n]
                require(previous is None and 0 <= event["bytes"] <= reserved, "Invalid transfer charge")
                self.attempts[n][1] = event["bytes"]
                self.total_charged -= reserved - event["bytes"]
        require(len(self.attempts) <= max_requests and self.total_charged <= max_bytes, "Transfer history exceeds limits")

    @property
    def stats(self):
        with self.lock:
            return {"requests": len(self.attempts), "charged_bytes": self.total_charged,
                    "body_bytes_read": sum(body for _, body in self.attempts.values() if body is not None),
                    "interrupted_reservations": sum(body is None for _, body in self.attempts.values())}

    @contextmanager
    def transfer(self, object_key, max_bytes):
        require(max_bytes > 0, "Transfer size must be positive")
        with self.lock:
            number = len(self.attempts)
            if number >= self.config["max_requests"] or self.total_charged + max_bytes > self.config["max_bytes"]:
                raise TransferLimit("Persistent RRG transfer budget exhausted")
            append_event(self.events, {"event": "reserve", "number": number, "object": str(object_key), "bytes": max_bytes})
            self.attempts[number] = [max_bytes, None]
            self.total_charged += max_bytes
        read = 0

        def consume(length):
            nonlocal read
            require(length >= 0, "Invalid byte count")
            read = min(max_bytes, read + length)

        started = monotonic()
        try:
            yield consume
        finally:
            elapsed = monotonic() - started
            with self.lock:
                append_event(self.events, {"event": "complete", "number": number, "bytes": read,
                                           "elapsed_seconds": elapsed})
                self.attempts[number][1] = read
                self.total_charged -= max_bytes - read


def checkpoint(root, receipt, binding, paths=None):
    """Return a verified checkpoint, or write one for completed outputs."""
    root, receipt = Path(root), Path(receipt)
    pin = digest(binding)
    if paths is None:
        if not receipt.exists():
            return None
        saved = read_json(receipt)
        require(saved["binding"] == pin, "RRG checkpoint inputs changed")
        for name, checksum in saved["files"].items():
            require(file_sha(asset(root, name)) == checksum, f"RRG checkpoint file changed: {name}")
        return saved
    saved = {"binding": pin, "files": {name: file_sha(asset(root, name)) for name in sorted(paths)}}
    write_json(receipt, saved)
    return saved
