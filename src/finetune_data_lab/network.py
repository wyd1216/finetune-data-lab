"""Bounded, cached reads from the public services used by source connectors.

The cache is local to one run. Completed reads survive restarts; network bytes,
including failed partial reads, count against a durable per-run download ledger.
Remote data never supplies credentials, arbitrary hosts, ports or executable code.
"""
from __future__ import annotations

import email.utils
import hashlib
import ipaddress
import json
import random
import socket
import time
import zlib
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Self
from urllib.parse import urljoin, urlsplit

import httpx

from .storage import write_json


class FetchError(RuntimeError):
    """A public source could not be retrieved safely."""


class DownloadLimit(FetchError):
    """The run or individual response exceeded its byte limit."""


def _addresses(host: str) -> list[str]:
    return sorted({item[4][0] for item in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)})


class Fetcher:
    """HTTPS-only reads, with an allowlist checked again on every redirect.

    Only the explicitly supported source domains below are allowed. In addition to
    that allowlist, DNS answers must all be public. Tests inject both a transport
    and resolver; the production path always performs the DNS check.
    """

    HOSTS = frozenset({"huggingface.co", "datasets-server.huggingface.co", "eutils.ncbi.nlm.nih.gov",
                       "pmc-oa-opendata.s3.amazonaws.com", "api.figshare.com", "ndownloader.figshare.com",
                       "s3-eu-west-1.amazonaws.com"})
    SUFFIXES = (".huggingface.co", ".hf.co")

    def __init__(self, cache_dir: Path, max_download_bytes: int, retries: int = 2, *,
                 transport: httpx.BaseTransport | None = None,
                 resolver: Callable[[str], list[str]] = _addresses,
                 min_interval: float = 0.35, sleep: Callable[[float], None] = time.sleep):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.cache_dir / "download_ledger.json"
        self.limit = max_download_bytes
        self.retries = retries
        self.resolver = resolver
        self.min_interval = min_interval
        self.sleep = sleep
        self.last_request: dict[str, float] = {}
        self.downloaded = 0
        if self.ledger_path.exists():
            try:
                self.downloaded = json.loads(self.ledger_path.read_text())["downloaded_bytes"]
            except (ValueError, TypeError, KeyError) as exc:
                raise FetchError("Invalid download ledger") from exc
            if type(self.downloaded) is not int or self.downloaded < 0:
                raise FetchError("Invalid download ledger")
        self.client = httpx.Client(transport=transport, follow_redirects=False,
                                  timeout=httpx.Timeout(30, connect=10),
                                  limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
                                  headers={"User-Agent": "finetune-data-lab/0.1 (automated dataset research)",
                                           "Accept-Encoding": "identity"},
                                  trust_env=True)

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    MAX_RETRY_AFTER_SECONDS = 30.0

    def _validate_url_syntax(self, url: str) -> str:
        try:
            parts = urlsplit(url)
            host = (parts.hostname or "").lower().rstrip(".")
            if (parts.scheme != "https" or not host or parts.username or parts.password or
                    parts.port not in (None, 443) or parts.fragment):
                raise FetchError("Source URL must be HTTPS without credentials, fragments or custom ports")
            if host not in self.HOSTS and not any(host.endswith(suffix) for suffix in self.SUFFIXES):
                raise FetchError("Source URL host is outside supported public services")
            if host == "s3-eu-west-1.amazonaws.com" and parts.path != "/pfigshare-u-files/50653575/BTXRD.zip":
                raise FetchError("S3 download is outside the pinned BTXRD archive")
            return host
        except ValueError as exc:
            raise FetchError("Source URL or DNS resolution is invalid") from exc

    def _resolve_public_ips(self, host: str) -> None:
        try:
            addresses = self.resolver(host)
            if not addresses:
                raise FetchError("Source URL resolves to a non-public address")
            for ip in addresses:
                ip_obj = ipaddress.ip_address(ip)
                if not ip_obj.is_global or ip_obj.is_multicast:
                    raise FetchError("Source URL resolves to a non-public address")
        except (ValueError, OSError) as exc:
            raise FetchError("Source URL or DNS resolution is invalid") from exc

    def _validate_url(self, url: str) -> str:
        host = self._validate_url_syntax(url)
        self._resolve_public_ips(host)
        return host

    @classmethod
    def _retry_delay(cls, attempt: int, retry_after: str | None = None) -> float:
        if isinstance(retry_after, str):
            value = retry_after.strip()
            if value.isascii() and value.isdecimal():
                stripped = value.lstrip("0") or "0"
                if len(stripped) > len(str(int(cls.MAX_RETRY_AFTER_SECONDS))):
                    return cls.MAX_RETRY_AFTER_SECONDS
                return min(float(int(stripped)), cls.MAX_RETRY_AFTER_SECONDS)
            if value:
                try:
                    parsed = email.utils.parsedate_to_datetime(value)
                except (TypeError, ValueError, IndexError, OverflowError):
                    parsed = None
                if parsed is not None:
                    if parsed.tzinfo is None:
                        parsed = parsed.replace(tzinfo=timezone.utc)
                    delta = (parsed - datetime.now(timezone.utc)).total_seconds()
                    return min(max(delta, 0.0), cls.MAX_RETRY_AFTER_SECONDS)
        base = min(2 ** attempt, 4)
        return base + random.uniform(0.0, min(0.25 * base, 0.5))

    def _read_body(self, response: httpx.Response, max_bytes: int, write: Callable[[bytes], object],
                   *, accept_gzip: bool = False) -> int:
        """Reserve once before streaming, then settle even an interrupted response.

        This fetcher has one writer per run. A hard process stop leaves a
        conservative charge, bounded by the smaller of the response and run
        limits when the server does not supply a length.
        """
        encoding = response.headers.get("content-encoding", "identity").strip().lower() or "identity"
        if not accept_gzip:
            if encoding != "identity":
                raise FetchError("Unexpected compressed HTTP response; identity encoding required")
        elif encoding not in {"identity", "gzip"}:
            raise FetchError(f"Unsupported HTTP content encoding: {encoding}")
        remaining = min(max_bytes, self.limit - self.downloaded)
        length = self._content_length(response)
        if remaining < 0 or (length is not None and length > remaining):
            raise DownloadLimit("Source response exceeds remaining download byte budget")
        reserved = self.downloaded + (remaining if length is None else length)
        write_json(self.ledger_path, {"downloaded_bytes": reserved})
        size = 0
        decompressed_size = 0
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS) if encoding == "gzip" else None
        try:
            # Preserve transport chunk boundaries so short failures are charged.
            if response.is_stream_consumed:
                if encoding == "gzip":
                    if not isinstance(response.stream, httpx.SyncByteStream):
                        raise FetchError("Compressed HTTP response stream was already consumed")
                    stream = response.stream
                else:
                    stream = [response.content]
            else:
                stream = response.iter_raw()
            for chunk in stream:
                size += len(chunk)
                self.downloaded += len(chunk)
                if size > remaining:
                    raise DownloadLimit("Source response exceeds download byte budget")
                if length is not None and size > length:
                    raise FetchError("Source Content-Length mismatch")
                if decompressor is None:
                    write(chunk)
                else:
                    pending = chunk
                    while pending:
                        allowance = max_bytes - decompressed_size
                        if allowance < 0:
                            raise DownloadLimit("Decompressed response exceeds per-response byte limit")
                        try:
                            output = decompressor.decompress(pending, max_length=allowance + 1)
                        except zlib.error as exc:
                            raise FetchError("Invalid gzip response stream") from exc
                        decompressed_size += len(output)
                        if decompressed_size > max_bytes:
                            raise DownloadLimit("Decompressed response exceeds per-response byte limit")
                        if output:
                            write(output)
                        if decompressor.unconsumed_tail:
                            pending = decompressor.unconsumed_tail
                        elif decompressor.eof:
                            unused = decompressor.unused_data
                            if not unused:
                                break
                            decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
                            pending = unused
                        else:
                            break
            if length is not None and size != length:
                raise FetchError("Source Content-Length mismatch")
            if decompressor is not None and not decompressor.eof:
                raise FetchError("Truncated gzip response stream")
            return size
        finally:
            if self.downloaded != reserved:
                write_json(self.ledger_path, {"downloaded_bytes": self.downloaded})

    def get(self, url: str, *, max_bytes: int = 20_000_000, accept_gzip: bool = False) -> bytes:
        # Validate cache keys locally first; only resolve DNS on a cache miss.
        first_host = self._validate_url_syntax(url)
        key = hashlib.sha256(url.encode()).hexdigest()
        cached = self.cache_dir / f"{key}.bin"
        sidecar = self.cache_dir / f"{key}.json"
        if cached.is_symlink() or sidecar.is_symlink():
            raise FetchError("Invalid source cache receipt")
        if cached.exists() and sidecar.exists():
            try:
                meta = json.loads(sidecar.read_text())
                if cached.stat().st_size > max_bytes:
                    raise DownloadLimit("Cached response exceeds per-response byte limit")
                data = cached.read_bytes()
            except DownloadLimit:
                raise
            except (OSError, ValueError) as exc:
                raise FetchError("Invalid source cache receipt") from exc
            if (not isinstance(meta, dict) or type(meta.get("bytes")) is not int
                    or meta["bytes"] != len(data) or hashlib.sha256(data).hexdigest() != meta.get("sha256")):
                raise FetchError("Source cache checksum mismatch")
            return data
        request_headers = {"Accept-Encoding": "gzip"} if accept_gzip else None
        for attempt in range(self.retries + 1):
            if self.downloaded >= self.limit:
                raise DownloadLimit("Run download byte budget exhausted")
            current = url
            retry_after: str | None = None
            try:
                for redirect in range(6):
                    if not attempt and not redirect:
                        self._resolve_public_ips(first_host)
                        host = first_host
                    else:
                        host = self._validate_url(current)
                    delay = self.min_interval - (time.monotonic() - self.last_request.get(host, 0))
                    if delay > 0:
                        self.sleep(delay)
                    self.last_request[host] = time.monotonic()
                    with self.client.stream("GET", current, headers=request_headers) as response:
                        if response.status_code in (301, 302, 303, 307, 308):
                            if redirect == 5 or "location" not in response.headers:
                                raise FetchError("Source redirect chain is invalid or too long")
                            current = urljoin(current, response.headers["location"])
                            continue
                        if response.status_code in (429, 500, 502, 503, 504):
                            if response.status_code in (429, 503):
                                retry_after = response.headers.get("retry-after")
                            raise httpx.HTTPStatusError("Transient source response", request=response.request,
                                                        response=response)
                        if response.status_code != 200:
                            raise FetchError(f"Source returned HTTP {response.status_code}")
                        chunks = bytearray()
                        self._read_body(response, max_bytes, chunks.extend, accept_gzip=accept_gzip)
                        data = bytes(chunks)
                        temporary = cached.with_suffix(".tmp")
                        temporary.write_bytes(data)
                        temporary.replace(cached)
                        write_json(sidecar, {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
                        return data
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                if attempt == self.retries:
                    raise FetchError(f"Source request failed after {attempt + 1} attempt(s): {type(exc).__name__}") from exc
                self.sleep(self._retry_delay(attempt, retry_after))
        raise FetchError("Source returned no response")

    def json(self, url: str, *, max_bytes: int = 10_000_000, accept_gzip: bool = False):
        try:
            return json.loads(self.get(url, max_bytes=max_bytes, accept_gzip=accept_gzip))
        except (ValueError, UnicodeError) as exc:
            raise FetchError("Source returned invalid JSON") from exc

    @staticmethod
    def _content_length(response: httpx.Response) -> int | None:
        value = response.headers.get("content-length")
        if value is None:
            return None
        try:
            if not value.isascii() or not value.isdecimal():
                raise ValueError("non-decimal length")
            return int(value)
        except ValueError as exc:
            raise FetchError("Invalid source Content-Length") from exc

    def _stream_archive(self, response, temporary: Path, max_bytes: int) -> dict:
        sha, md5 = hashlib.sha256(), hashlib.md5()
        with temporary.open("wb") as handle:
            def write(chunk):
                handle.write(chunk)
                sha.update(chunk)
                md5.update(chunk)

            size = self._read_body(response, max_bytes, write)
        return {"sha256": sha.hexdigest(), "md5": md5.hexdigest(), "bytes": size}

    def download(self, url: str, destination: Path, *, max_bytes: int,
                 expected_size: int | None = None, expected_md5: str | None = None) -> Path:
        """Stream a large original asset to disk with durable budget accounting.

        Only a complete verified file is published. Interrupted bytes still cost
        budget; a retry starts a fresh temporary file. Existing assets are verified
        against their receipt and requested identity before reuse, never replaced.
        """
        first_host = self._validate_url_syntax(url)
        destination = Path(destination)
        sidecar = destination.with_name(destination.name + ".download.json")
        temporary = destination.with_name(destination.name + ".part")
        if max_bytes <= 0 or (expected_size is not None and expected_size <= 0):
            raise ValueError("Download sizes must be positive")

        def hashes(path):
            sha, md5, size = hashlib.sha256(), hashlib.md5(), 0
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    sha.update(chunk)
                    md5.update(chunk)
                    size += len(chunk)
            return {"sha256": sha.hexdigest(), "md5": md5.hexdigest(), "bytes": size}

        def validate(actual):
            if actual["bytes"] > max_bytes:
                raise DownloadLimit("Archive exceeds per-response byte limit")
            if expected_size is not None and actual["bytes"] != expected_size:
                raise FetchError("Archive size mismatch")
            if expected_md5 is not None and actual["md5"].lower() != expected_md5.lower():
                raise FetchError("Archive MD5 mismatch")

        if destination.is_symlink() or sidecar.is_symlink() or temporary.is_symlink():
            raise FetchError("Archive download paths must not be symlinks")
        if destination.exists():
            if not sidecar.exists():
                raise FetchError("Existing archive has no download receipt")
            try:
                receipt = json.loads(sidecar.read_text())
            except (OSError, ValueError) as exc:
                raise FetchError("Invalid archive download receipt") from exc
            actual = hashes(destination)
            validate(actual)
            if receipt != actual | {"url": url}:
                raise FetchError("Existing archive checksum or identity mismatch")
            return destination
        if expected_size is not None and expected_size > max_bytes:
            raise DownloadLimit("Archive exceeds per-response byte limit")
        destination.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(self.retries + 1):
            if self.downloaded >= self.limit or (expected_size is not None and
                    expected_size > self.limit - self.downloaded):
                raise DownloadLimit("Archive exceeds remaining download byte budget")
            current = url
            retry_after: str | None = None
            try:
                for redirect in range(6):
                    if not attempt and not redirect:
                        self._resolve_public_ips(first_host)
                        host = first_host
                    else:
                        host = self._validate_url(current)
                    delay = self.min_interval - (time.monotonic() - self.last_request.get(host, 0))
                    if delay > 0:
                        self.sleep(delay)
                    self.last_request[host] = time.monotonic()
                    with self.client.stream("GET", current) as response:
                        if response.status_code in (301, 302, 303, 307, 308):
                            if redirect == 5 or "location" not in response.headers:
                                raise FetchError("Source redirect chain is invalid or too long")
                            current = urljoin(current, response.headers["location"])
                            continue
                        if response.status_code in (429, 500, 502, 503, 504):
                            if response.status_code in (429, 503):
                                retry_after = response.headers.get("retry-after")
                            raise httpx.HTTPStatusError("Transient source response", request=response.request,
                                                       response=response)
                        if response.status_code != 200:
                            raise FetchError(f"Archive source returned HTTP {response.status_code}")
                        actual = self._stream_archive(response, temporary, max_bytes)
                        validate(actual)
                        # Receipt first: a crash before rename leaves only a
                        # temporary payload, which the next attempt can replace.
                        write_json(sidecar, actual | {"url": url})
                        temporary.replace(destination)
                        return destination
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                if attempt == self.retries:
                    raise FetchError(f"Archive request failed after {attempt + 1} attempt(s): {type(exc).__name__}") from exc
                self.sleep(self._retry_delay(attempt, retry_after))
            finally:
                temporary.unlink(missing_ok=True)
        raise FetchError("Archive source returned no response")
