"""Run-local, metadata-only HTTPS cache with an append-only budget journal.

No image/archive endpoint is permitted. An unfinished process reserves its whole
response ceiling; recovery charges the unread reservation as unknown rather than
silently resetting potentially transferred bytes.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlsplit

import httpx

from .network import _addresses
from .storage import digest, read_json, write_json

EAY_PAGE = "https://www.cancerimagingarchive.net/collection/eay131/"
EAY_ANNOTATION_PAGE = "https://www.cancerimagingarchive.net/analysis-result/eay131-tumor-annotations/"
EAY_CLINICAL = "https://www.cancerimagingarchive.net/wp-content/uploads/EAY131_Clinical_data_v01_20260216.csv"
EAY_ANNOTATIONS = "https://www.cancerimagingarchive.net/wp-content/uploads/Metadata_Report_EAY131_Tumor_Annotationsv2_2026-03-24.csv"
MULTICARE_RECORD = "https://zenodo.org/api/records/20416562"
MULTICARE_FILES = ("data_dictionary.csv", "metadata.parquet", "cases.parquet", "case_images.parquet", "captions_and_labels.csv")
NBIA_SERIES = "https://nbia.cancerimagingarchive.net/nbia-api/services/v4/getSeries"
VERSION = "bone-metadata-http-1"


class MetadataError(ValueError):
    pass


class MetadataBudget(MetadataError):
    pass


class MetadataFetchError(MetadataError):
    pass


def validate_url(url: str) -> str:
    p = urlsplit(url)
    if p.scheme != "https" or p.username or p.password or p.port not in (None, 443) or p.fragment:
        raise MetadataError("metadata URL must be credential-free HTTPS")
    allowed = url in {EAY_PAGE, EAY_ANNOTATION_PAGE, EAY_CLINICAL, EAY_ANNOTATIONS, MULTICARE_RECORD}
    if p.hostname == "zenodo.org" and p.query in ("", "download=1"):
        allowed |= p.path in {f"/records/20416562/files/{name}" for name in MULTICARE_FILES}
        allowed |= p.path in {f"/api/records/20416562/files/{name}/content" for name in MULTICARE_FILES}
    if p.hostname == "nbia.cancerimagingarchive.net" and p.path == "/nbia-api/services/v4/getSeries":
        q = parse_qs(p.query, keep_blank_values=True)
        allowed |= (set(q) == {"Collection", "PatientID", "format"} and q["Collection"] == ["EAY131"]
                    and q["format"] == ["json"] and len(q["PatientID"]) == 1
                    and bool(re.fullmatch(r"EAY131-[0-9]+", q["PatientID"][0])))
    if not allowed:
        raise MetadataError("URL is outside the pinned metadata endpoint/file allowlist")
    return p.hostname


def file_hashes(path: Path) -> dict:
    sha, md5, size = hashlib.sha256(), hashlib.md5(), 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            size += len(chunk); sha.update(chunk); md5.update(chunk)
    return {"sha256": sha.hexdigest(), "md5": md5.hexdigest(), "bytes": size}


class MetadataFetcher:
    def __init__(self, root: Path, *, max_bytes: int, max_attempts: int, retries: int = 1,
                 timeout: float = 60, transport=None, resolver=None, read_only=False):
        self.root = Path(root)
        self.read_only = read_only
        if self.root.is_symlink():
            raise MetadataError("metadata cache root must not be a symlink")
        if read_only and not self.root.is_dir():
            raise MetadataError("read-only metadata cache is missing")
        if not read_only:
            self.root.mkdir(exist_ok=True)
        self.ledger_path = self.root / "ledger.json"
        self.journal = self.root / "journal.jsonl"
        if any(p.is_symlink() for p in (self.ledger_path, self.journal)):
            raise MetadataError("metadata budget files must not be symlinks")
        if (type(max_bytes) is not int or not 0 < max_bytes <= 350_000_000
                or type(max_attempts) is not int or not 0 < max_attempts <= 80
                or type(retries) is not int or not 0 <= retries <= 2):
            raise MetadataError("invalid metadata budget")
        self.limit, self.attempt_limit, self.retries = max_bytes, max_attempts, retries
        self.contract = {"version": VERSION, "max_download_bytes": max_bytes,
                         "max_http_attempts": max_attempts, "retries": retries, "timeout": timeout}
        self.seq, self.previous = 0, None
        if self.journal.exists():
            if not self.ledger_path.is_file():
                raise MetadataError("metadata budget ledger is missing")
            snapshots = set()
            previous_state = None
            for line in self.journal.read_text().splitlines():
                event = json.loads(line)
                content = {k: v for k, v in event.items() if k != "sha256"}
                if (event.get("sequence") != self.seq or event.get("previous") != self.previous
                        or event.get("sha256") != digest(content)):
                    raise MetadataError("metadata budget journal integrity mismatch")
                self.state = event["state"]
                self._validate_state()
                if previous_state is not None:
                    before, after = previous_state["attempts"], self.state["attempts"]
                    if len(after) < len(before) or any(self.state["cache"].get(k) != v for k, v in previous_state["cache"].items()):
                        raise MetadataError("metadata journal cannot remove attempts or committed caches")
                    for old, new in zip(before, after):
                        if (any(old.get(k) != new.get(k) for k in ("url", "request_url", "ceiling", "retry", "redirect"))
                                or new["received_bytes"] < old["received_bytes"]
                                or new["unknown_bytes"] < old["unknown_bytes"]
                                or old["status"] not in {"started", "redirect"} and old != new):
                            raise MetadataError("metadata journal cannot rewind accounted requests")
                elif self.state["attempts"] or self.state["cache"]:
                    raise MetadataError("metadata journal lacks its empty initial budget state")
                previous_state = self.state
                snapshots.add(digest(self.state))
                self.seq += 1; self.previous = event["sha256"]
            if not snapshots or digest(read_json(self.ledger_path)) not in snapshots:
                raise MetadataError("metadata ledger is not a committed journal snapshot")
            if self.state.get("contract") != self.contract:
                raise MetadataError("metadata budget/configuration cannot change on resume")
            # Replay the last journal snapshot even if the JSON checkpoint was
            # rolled back or a process died between journal and checkpoint writes.
            for attempt in self.state["attempts"]:
                if attempt["status"] == "started":
                    attempt["unknown_bytes"] = attempt["ceiling"] - attempt["received_bytes"]
                    attempt["status"] = "interrupted_unknown_transfer"
            if not read_only:
                self._persist()
        else:
            if read_only:
                raise MetadataError("read-only metadata budget journal is missing")
            if any(self.root.iterdir()):
                raise MetadataError("existing metadata artifacts have no budget journal")
            self.state = {"contract": self.contract, "attempts": [], "cache": {}}
            self._persist()
        self.resolver = resolver or (_addresses if transport is None else lambda _: ["8.8.8.8"])
        self.client = httpx.Client(transport=transport, follow_redirects=False, timeout=timeout,
            headers={"Accept-Encoding": "identity", "User-Agent": "finetune-data-lab/metadata-audit-1"})

    def _validate_state(self):
        if (not isinstance(self.state, dict) or self.state.get("contract") != self.contract
                or not isinstance(self.state.get("attempts"), list) or not isinstance(self.state.get("cache"), dict)):
            raise MetadataError("invalid metadata budget state")
        for a in self.state["attempts"]:
            if (not isinstance(a, dict) or a.get("status") not in
                    {"started", "failed", "redirect", "complete", "interrupted_unknown_transfer"}
                    or any(type(a.get(k)) is not int or a[k] < 0 for k in ("received_bytes", "unknown_bytes", "ceiling"))
                    or a["ceiling"] <= 0 or a["unknown_bytes"] > a["ceiling"]
                    or a["status"] == "started" and a["received_bytes"] > a["ceiling"]):
                raise MetadataError("invalid metadata attempt accounting")
            validate_url(a["url"]); validate_url(a["request_url"])
        for key, entry in self.state["cache"].items():
            if (not isinstance(entry, dict) or key != digest(entry.get("url"))
                    or type(entry.get("attempt")) is not int or not 0 <= entry["attempt"] < len(self.state["attempts"])
                    or not isinstance(entry.get("hashes"), dict)):
                raise MetadataError("invalid metadata cache receipt")
            attempt = self.state["attempts"][entry["attempt"]]
            if (attempt["status"] != "complete" or attempt["request_url"] != entry["url"]
                    or attempt["url"] != entry["final_url"] or attempt["received_bytes"] != entry["hashes"].get("bytes")):
                raise MetadataError("metadata cache and attempt identity differ")

    def _persist(self):
        if self.read_only:
            raise MetadataError("read-only metadata cache cannot persist state")
        event = {"sequence": self.seq, "previous": self.previous, "state": self.state}
        event["sha256"] = digest(event)
        with self.journal.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True, ensure_ascii=False) + "\n")
            handle.flush(); os.fsync(handle.fileno())
        write_json(self.ledger_path, self.state)
        self.seq += 1; self.previous = event["sha256"]

    @property
    def stats(self):
        attempts = self.state["attempts"]
        received = sum(a["received_bytes"] for a in attempts)
        unknown = sum(a.get("unknown_bytes", 0) for a in attempts)
        reserved = sum(a["ceiling"] - a["received_bytes"] for a in attempts if a["status"] == "started")
        return {"http_attempts": len(attempts), "received_bytes": received, "unknown_transfer_charge": unknown,
                "accounted_bytes": received + unknown, "reserved_bytes": reserved,
                "max_http_attempts": self.attempt_limit, "max_download_bytes": self.limit,
                "cache_entries": len(self.state["cache"]), "journal_sha256": file_hashes(self.journal)["sha256"]}

    def close(self):
        self.client.close()

    def download(self, url, *, max_bytes, expected_size=None, expected_md5=None, expected_sha256=None):
        validate_url(url)  # Cache hits deliberately do not resolve DNS.
        key = digest(url)
        destination, partial = self.root / (key + ".bin"), self.root / (key + ".part")
        if any(p.is_symlink() for p in (destination, partial)):
            raise MetadataError("metadata cache paths must not be symlinks")

        def checked(path):
            actual = file_hashes(path)
            if (actual["bytes"] > max_bytes or expected_size is not None and actual["bytes"] != expected_size
                    or expected_md5 is not None and actual["md5"] != expected_md5
                    or expected_sha256 is not None and actual["sha256"] != expected_sha256):
                raise MetadataError("metadata size or pinned checksum mismatch")
            return actual

        cached = self.state["cache"].get(key)
        if cached:
            path = destination if destination.exists() else partial
            if (cached["url"] != url or not path.is_file() or checked(path) != cached["hashes"]
                    or self.state["attempts"][cached["attempt"]]["status"] != "complete"):
                raise MetadataError("metadata cache identity/checksum mismatch")
            if path == partial:
                if self.read_only:
                    return partial
                partial.replace(destination)
            return destination
        if self.read_only:
            raise MetadataError("read-only metadata cache cannot perform HTTP")
        if destination.exists():
            raise MetadataError("orphan completed metadata cache has no receipt")
        for retry in range(self.retries + 1):
            current = url
            for redirect in range(6):
                host = validate_url(current)
                addresses = self.resolver(host)
                if not addresses or any(not ipaddress.ip_address(ip).is_global for ip in addresses):
                    raise MetadataError("metadata URL resolves outside public internet")
                stats = self.stats
                ceiling = expected_size if expected_size is not None else max_bytes
                if ceiling > max_bytes or ceiling <= 0:
                    raise MetadataError("invalid metadata response ceiling")
                if stats["http_attempts"] >= self.attempt_limit or stats["accounted_bytes"] + ceiling > self.limit:
                    raise MetadataBudget("persistent metadata HTTP/byte budget exhausted")
                attempt = {"url": current, "request_url": url, "status": "started", "received_bytes": 0,
                           "unknown_bytes": 0, "ceiling": ceiling, "retry": retry, "redirect": redirect}
                self.state["attempts"].append(attempt); self._persist()
                try:
                    with self.client.stream("GET", current) as response:
                        attempt["http_status"] = response.status_code
                        attempt["response_framing"] = {key: response.headers.get(key)
                            for key in ("content-length", "content-encoding", "transfer-encoding")}
                        if response.headers.get("content-encoding", "identity").lower() != "identity":
                            raise MetadataFetchError("compressed metadata HTTP response is unsupported")
                        length = int(response.headers["content-length"]) if "content-length" in response.headers else None
                        if length is not None and (length < 0 or length > ceiling):
                            raise MetadataFetchError("metadata response exceeds its byte ceiling")
                        # No rechunking buffer: every yielded raw transport chunk
                        # is journaled, including a short chunk before a disconnect.
                        stream = (response.content[i:i + 262144] for i in range(0, len(response.content), 262144)) if response.is_stream_consumed else response.iter_raw()
                        with partial.open("wb") as handle:
                            for chunk in stream:
                                attempt["received_bytes"] += len(chunk)
                                if attempt["received_bytes"] > ceiling:
                                    # A protocol-invalid overrun is still real
                                    # received data. Persist a terminal state,
                                    # never an impossible pending reservation.
                                    attempt["status"] = "failed"
                                    attempt["error_type"] = "MetadataBudget"
                                    attempt["error"] = "metadata response exceeded reserved byte ceiling"
                                    self._persist()
                                    raise MetadataBudget("metadata response exceeded reserved byte ceiling")
                                self._persist()
                                handle.write(chunk)
                            handle.flush(); os.fsync(handle.fileno())
                        if length is not None and length != attempt["received_bytes"]:
                            raise MetadataFetchError("metadata response Content-Length mismatch")
                        if response.status_code in (301, 302, 303, 307, 308):
                            attempt["status"] = "redirect"; self._persist()
                            if redirect == 5 or "location" not in response.headers:
                                raise MetadataFetchError("metadata redirect limit exceeded")
                            current = urljoin(current, response.headers["location"])
                            continue
                        if response.status_code != 200:
                            raise MetadataFetchError(f"metadata HTTP {response.status_code}")
                    hashes = checked(partial)
                    attempt["status"] = "complete"
                    self.state["cache"][key] = {"url": url, "final_url": current, "hashes": hashes,
                                              "attempt": len(self.state["attempts"]) - 1}
                    self._persist(); partial.replace(destination)
                    return destination
                except (httpx.HTTPError, MetadataError, ValueError) as exc:
                    attempt["status"] = "failed"; attempt["error_type"] = type(exc).__name__
                    attempt["error"] = str(exc); self._persist()
                    transient = isinstance(exc, httpx.TransportError) or attempt.get("http_status") in {429, 500, 502, 503, 504}
                    if isinstance(exc, MetadataBudget) or not transient or retry == self.retries:
                        if isinstance(exc, MetadataError):
                            raise
                        raise MetadataFetchError(f"metadata request failed: {type(exc).__name__}") from exc
                    break
        raise MetadataFetchError("metadata request retries exhausted")
