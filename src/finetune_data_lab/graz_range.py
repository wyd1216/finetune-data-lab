"""Bounded, resumable member-only reads from the fixed public GRAZ ZIPs.

Partial ZIP ranges verify original member bytes/CRC, not whole-archive MD5.
Unknown interrupted requests retain their full persisted reservation. No image
or source identity is inferred by this transport; the caller binds its frozen
member directory/selection with binding_sha256.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import time
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

from .graz_benchmark import FILE_PINS, _member_fields, _unpack_member
from .storage import RunLock, digest, read_json, write_json

VERSION = "graz-pinned-member-range-1"


class BudgetStop(RuntimeError):
    """The fixed request/transfer or per-member attempt budget is exhausted."""


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _require(value, reason):
    if not value:
        raise ValueError(reason)


def _url(value):
    _require(isinstance(value, str) and len(value) <= 8192 and all(32 < ord(c) < 127 for c in value),
             "Invalid HTTPS range destination")
    parsed = urlsplit(value)
    try:
        port = parsed.port
    except ValueError:
        raise ValueError("Invalid range destination port") from None
    host = (parsed.hostname or "").lower()
    _require(parsed.scheme == "https" and port in (None, 443) and not parsed.username
             and not parsed.password and not parsed.fragment
             and (host.endswith(".figshare.com") or host.endswith(".amazonaws.com")),
             "Range redirect destination is outside the explicit HTTPS allowlist")
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


class RangeClient:
    def __init__(self, root, binding_sha256, max_requests=80, max_bytes=60_000_000,
                 transport=None, read_only=False):
        _require(isinstance(binding_sha256, str) and re.fullmatch(r"[0-9a-f]{64}", binding_sha256),
                 "Range binding must be a SHA256")
        _require(type(max_requests) is int and 0 < max_requests <= 80
                 and type(max_bytes) is int and 0 < max_bytes <= 60_000_000,
                 "Range budgets must be positive and within 80 requests / 60MB")
        self.root = Path(root).resolve()
        self.read_only = read_only
        self.path = self.root / "download-ledger.json"
        self.config = {"version": VERSION, "binding_sha256": binding_sha256,
            "max_requests": max_requests, "max_bytes": max_bytes,
            "max_attempts_per_range": 2, "max_redirects_per_attempt": 5,
            "implementation_sha256": _sha(Path(__file__).read_bytes()),
            "unpacker_implementation_sha256": _sha(Path(__file__).with_name("graz_benchmark.py").read_bytes()),
            "file_pins": {str(key): list(value) for key, value in FILE_PINS.items()}}
        self.ledger = self._load()
        self._http = None if read_only else httpx.Client(transport=transport, follow_redirects=False,
            timeout=httpx.Timeout(30), headers={"Accept-Encoding": "identity",
            "User-Agent": "finetune-data-lab-graz-pinned-range/1"})

    @property
    def stats(self):
        attempts = self.ledger["attempts"]
        return {"attempts": len(attempts), "body_bytes_read": sum(a["body_bytes_read"] for a in attempts),
                "charged_bytes": sum(a["charged_bytes"] for a in attempts),
                "unknown_reserved_attempts": sum(a["status"] == "reserved" for a in attempts)}

    def _load(self):
        if not self.path.exists():
            if self.read_only:
                raise ValueError("Read-only range ledger is missing")
            return {"config": self.config, "attempts": []}
        _require(not self.path.is_symlink() and self.path.is_file(), "Unsafe range ledger")
        value = read_json(self.path)
        _require(isinstance(value, dict) and value.get("config") == self.config
                 and isinstance(value.get("attempts"), list), "Range ledger binding or budgets changed")
        trials = {}
        for index, row in enumerate(value["attempts"]):
            _require(isinstance(row, dict) and row.get("request_index") == index
                     and row.get("status") in {"reserved", "redirect", "complete", "failed"}
                     and type(row.get("trial")) is int and 0 <= row["trial"] < 2
                     and type(row.get("redirect_index")) is int and 0 <= row["redirect_index"] <= 5,
                     "Malformed or duplicate range attempt")
            fid = row.get("file_id")
            _require(type(fid) is int and fid in FILE_PINS, "Unpinned archive in range ledger")
            start, end = row.get("range_start"), row.get("range_end")
            _require(type(start) is int and type(end) is int and 0 <= start <= end < FILE_PINS[fid][1]
                     and row.get("archive_size") == FILE_PINS[fid][1], "Malformed ledger range")
            length = end - start + 1
            reserve = length + min(32768, length)
            _require(row.get("reserved_upper_bound") == reserve
                     and type(row.get("body_bytes_read")) is int and 0 <= row["body_bytes_read"] <= reserve
                     and type(row.get("charged_bytes")) is int and 0 <= row["charged_bytes"] <= reserve
                     and isinstance(row.get("logical_key"), str)
                     and re.fullmatch(r"[0-9a-f]{64}", row["logical_key"]), "Invalid persisted range charge")
            _url(row.get("url_without_query"))
            if row["status"] in {"reserved", "failed"}:
                _require(row["charged_bytes"] == reserve, "Unknown/failed range reservation was refunded")
            elif row["status"] == "redirect":
                _require(row.get("http_status") in {301, 302, 303, 307, 308}
                         and row["charged_bytes"] == row["body_bytes_read"] == 0,
                         "Invalid redirect charge")
                _url(row.get("redirect_without_query"))
            else:
                _require(row.get("http_status") == 206 and row["body_bytes_read"] == row["charged_bytes"] == length
                         and row.get("response_headers", {}).get("content-range") == f"bytes {start}-{end}/{FILE_PINS[fid][1]}"
                         and row.get("response_headers", {}).get("content-encoding", "identity") in ("", "identity")
                         and re.fullmatch(r"[0-9a-f]{64}", row.get("response_sha256", "")),
                         "Invalid completed range attempt")
                if "content-length" in row["response_headers"]:
                    _require(row["response_headers"]["content-length"] == str(length),
                             "Completed range Content-Length changed")
            key = (row["logical_key"], row["trial"])
            old = trials.get(key)
            _require(row["redirect_index"] == (old["redirect_index"] + 1 if old else 0),
                     "Non-contiguous redirect attempt chain")
            if old:
                _require(old["status"] == "redirect" and row["url_without_query"] == old["redirect_without_query"],
                         "Redirect attempt destination changed")
            else:
                _require(row["url_without_query"] == f"https://ndownloader.figshare.com/files/{fid}",
                         "Member attempt did not begin at its pinned download URL")
                previous = trials.get((row["logical_key"], row["trial"] - 1))
                _require(row["trial"] == 0 or previous is not None and previous["status"] != "complete",
                         "Member trial skipped or repeated a completed response")
            trials[key] = row
        _require(len(value["attempts"]) <= self.config["max_requests"]
                 and sum(r["charged_bytes"] for r in value["attempts"]) <= self.config["max_bytes"],
                 "Persisted range budget exceeded")
        return value

    def _save(self):
        write_json(self.path, self.ledger)

    def _request(self, url, fid, start, end, key, trial, redirect_index):
        _url(url)
        length = end - start + 1
        chunk_size = min(32768, length)
        reserve = length + chunk_size  # covers one overlong yielded chunk before rejection
        if self.stats["attempts"] >= self.config["max_requests"]:
            raise BudgetStop("Range HTTP request budget exhausted")
        if self.stats["charged_bytes"] + reserve > self.config["max_bytes"]:
            raise BudgetStop("Range byte budget cannot reserve another request")
        row = {"request_index": len(self.ledger["attempts"]), "logical_key": key,
            "trial": trial, "redirect_index": redirect_index, "file_id": fid,
            "range_start": start, "range_end": end, "archive_size": FILE_PINS[fid][1],
            "url_without_query": _url(url), "url_sha256": _sha(url.encode()),
            "status": "reserved", "body_bytes_read": 0,
            "reserved_upper_bound": reserve, "charged_bytes": reserve}
        self.ledger["attempts"].append(row)
        self._save()  # must finish before dispatch; BaseException retains this reservation
        body = bytearray()
        try:
            with self._http.stream("GET", url, headers={"Range": f"bytes={start}-{end}"}) as response:
                row["http_status"] = response.status_code
                headers = {key.lower(): value for key, value in response.headers.items()
                           if key.lower() in {"content-range", "content-length", "content-encoding"}}
                row["response_headers"] = headers
                if response.status_code in {301, 302, 303, 307, 308}:
                    destination = urljoin(url, response.headers.get("location", ""))
                    _require(bool(response.headers.get("location")), "Range redirect missing Location")
                    safe_destination = _url(destination)
                    row.update(status="redirect", charged_bytes=0, redirect_without_query=safe_destination)
                    self._save()
                    return None, destination, row["request_index"]
                _require(response.status_code == 206, "Server did not honor the exact range with HTTP 206")
                _require(headers.get("content-range") == f"bytes {start}-{end}/{FILE_PINS[fid][1]}",
                         "Content-Range does not match the pinned archive request")
                _require(headers.get("content-encoding", "identity") in ("", "identity"),
                         "Encoded range responses are forbidden")
                if "content-length" in headers:
                    _require(headers["content-length"] == str(length), "Content-Length differs from exact range")
                began = time.monotonic()
                for chunk in response.iter_raw(chunk_size=chunk_size):
                    body.extend(chunk)
                    row["body_bytes_read"] = len(body)
                    _require(len(body) <= length, "Response body exceeds the exact range")
                    if time.monotonic() - began > 60:
                        raise TimeoutError("Range body wall-time budget exceeded")
                _require(len(body) == length, "Truncated exact range response")
            row.update(status="complete", charged_bytes=length, response_sha256=_sha(body))
            self._save()
            return bytes(body), None, row["request_index"]
        except Exception as exc:
            row.update(status="failed", charged_bytes=reserve, error=type(exc).__name__)
            self._save()
            raise

    def get(self, file_id, member, name):
        _require(type(file_id) is int and file_id in FILE_PINS and FILE_PINS[file_id][0].endswith(".zip"),
                 "Only fixed GRAZ ZIP archive IDs are allowed")
        m = _member_fields(member)
        _require(m["compressed_size"] > 0 and m["size"] > 0, "Empty source members are unsupported")
        _require(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,180}", name)
                 and ".." not in name, "Unsafe local range cache name")
        total = FILE_PINS[file_id][1]
        start = m["offset"]
        end = min(total - 1, start + 30 + len(m["name"].encode("utf-8")) + 4096 + m["compressed_size"] - 1)
        _require(0 <= start <= end < total and end - start + 1 <= 60_000_000,
                 "Member range exceeds pinned archive boundaries")
        key = digest({"binding": self.config["binding_sha256"], "file_id": file_id, "member": m})
        expected = {"version": VERSION, "binding_sha256": self.config["binding_sha256"],
            "logical_key": key, "archive_file_id": file_id, "archive_name": FILE_PINS[file_id][0],
            "archive_size": total, "member": m, "range_start": start, "range_end": end,
            "cache_name": name, "whole_archive_md5_verified": False}
        if self.read_only:
            self.ledger = self._load()
            return self._cached(expected, key, name, required=True)
        with RunLock(self.root):
            self.ledger = self._load()
            cached = self._cached(expected, key, name, required=False)
            if cached is not None:
                return cached
            previous = [r for r in self.ledger["attempts"] if r["logical_key"] == key]
            if any(row["status"] == "complete" for row in previous):
                raise ValueError("Completed HTTP response has missing cache; refusing to repurchase it")
            first_trial = max((r["trial"] for r in previous), default=-1) + 1
            if first_trial >= 2:
                raise BudgetStop("Member range attempt limit exhausted")
            last = None
            for trial in range(first_trial, 2):
                # Keep host/path pinned while avoiding a proxy-cached expired
                # signed redirect. The persisted attempt index is monotonic.
                url = (f"https://ndownloader.figshare.com/files/{file_id}"
                       f"?reference_range={start}-{end}&attempt={len(self.ledger['attempts'])}")
                try:
                    for redirect_index in range(6):
                        raw, destination, request_index = self._request(url, file_id, start, end, key, trial, redirect_index)
                        if destination is None:
                            value = _unpack_member(raw, m)
                            path, receipt_path = self._paths(name)
                            path.parent.mkdir(parents=True, exist_ok=True)
                            with path.open("xb") as stream:
                                stream.write(raw)
                                stream.flush()
                                import os
                                os.fsync(stream.fileno())
                            write_json(receipt_path, expected | {"final_request_index": request_index,
                                "attempt_sha256": digest(self.ledger["attempts"][request_index]),
                                "bytes": len(raw), "sha256": _sha(raw),
                                "uncompressed_bytes": len(value), "uncompressed_sha256": _sha(value)})
                            return value
                        if redirect_index == 5:
                            raise ValueError("Member range redirect limit exhausted")
                        url = destination
                except BudgetStop:
                    raise
                except Exception as exc:
                    last = exc
                    if any(r["logical_key"] == key and r["status"] == "complete" for r in self.ledger["attempts"]):
                        raise
            raise ValueError("Member range failed after at most two attempts") from last

    def _paths(self, name):
        return self.root / "ranges" / (name + ".bin"), self.root / "ranges" / (name + ".receipt.json")

    def _cached(self, expected, key, name, *, required):
        path, receipt_path = self._paths(name)
        if not path.exists() and not receipt_path.exists():
            if required:
                raise ValueError("Read-only range cache is missing")
            return None
        _require(path.is_file() and receipt_path.is_file() and not path.is_symlink() and not receipt_path.is_symlink()
                 and not path.parent.is_symlink(), "Incomplete or unsafe range cache/receipt")
        receipt = read_json(receipt_path)
        _require(all(receipt.get(k) == v for k, v in expected.items()), "Range receipt request/member binding changed")
        index = receipt.get("final_request_index")
        _require(type(index) is int and 0 <= index < len(self.ledger["attempts"]), "Range receipt attempt is missing")
        attempt = self.ledger["attempts"][index]
        _require(attempt["status"] == "complete" and attempt["logical_key"] == key
                 and receipt.get("attempt_sha256") == digest(attempt)
                 and all(attempt.get(k) == expected[e] for k, e in
                         (("file_id", "archive_file_id"), ("archive_size", "archive_size"),
                          ("range_start", "range_start"), ("range_end", "range_end"))),
                 "Cached range is not bound to its completed HTTP attempt")
        raw = path.read_bytes()
        _require(len(raw) == expected["range_end"] - expected["range_start"] + 1
                 and receipt.get("bytes") == len(raw) and receipt.get("sha256") == _sha(raw)
                 and attempt.get("response_sha256") == _sha(raw), "Cached range bytes changed")
        value = _unpack_member(raw, expected["member"])
        _require(receipt.get("uncompressed_bytes") == len(value)
                 and receipt.get("uncompressed_sha256") == _sha(value), "Cached member bytes changed")
        return value

    def close(self):
        if self._http is not None:
            self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
