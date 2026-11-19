"""Bounded, cached reads from the public services used by source connectors.

The cache is local to one run. Completed reads survive restarts; network bytes,
including failed partial reads, count against a durable per-run download ledger.
Remote data never supplies credentials, arbitrary hosts, ports or executable code.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import socket
import time
from pathlib import Path
from typing import Callable
from urllib.parse import urljoin, urlsplit

import httpx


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

    HOSTS = {"huggingface.co", "datasets-server.huggingface.co", "eutils.ncbi.nlm.nih.gov",
             "pmc-oa-opendata.s3.amazonaws.com", "api.figshare.com", "ndownloader.figshare.com",
             "s3-eu-west-1.amazonaws.com"}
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
            self.downloaded = int(json.loads(self.ledger_path.read_text())["downloaded_bytes"])
            if self.downloaded < 0:
                raise FetchError("Invalid download ledger")
        self.client = httpx.Client(transport=transport, follow_redirects=False,
                                  timeout=httpx.Timeout(30, connect=10),
                                  headers={"User-Agent": "finetune-data-lab/0.1 (automated dataset research)",
                                           "Accept-Encoding": "identity"},
                                  trust_env=True)

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "Fetcher":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _validate_url(self, url: str) -> str:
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
            addresses = self.resolver(host)
            if not addresses or any(not ipaddress.ip_address(ip).is_global for ip in addresses):
                raise FetchError("Source URL resolves to a non-public address")
            return host
        except (ValueError, OSError) as exc:
            raise FetchError("Source URL or DNS resolution is invalid") from exc

    def _charge(self, count: int) -> None:
        self.downloaded += count
        temporary = self.ledger_path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"downloaded_bytes": self.downloaded}))
        temporary.replace(self.ledger_path)

    def get(self, url: str, *, max_bytes: int = 20_000_000) -> bytes:
        # Validate cache keys too, so an unsafe URL is never accepted from cache.
        self._validate_url(url)
        key = hashlib.sha256(url.encode()).hexdigest()
        cached = self.cache_dir / f"{key}.bin"
        sidecar = self.cache_dir / f"{key}.json"
        if cached.exists() and sidecar.exists():
            meta = json.loads(sidecar.read_text())
            if cached.stat().st_size > max_bytes:
                raise DownloadLimit("Cached response exceeds per-response byte limit")
            data = cached.read_bytes()
            if hashlib.sha256(data).hexdigest() != meta["sha256"]:
                raise FetchError("Source cache checksum mismatch")
            return data
        if self.downloaded >= self.limit:
            raise DownloadLimit("Run download byte budget exhausted")
        for attempt in range(self.retries + 1):
            current = url
            try:
                for redirect in range(6):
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
                            raise httpx.HTTPStatusError("Transient source response", request=response.request,
                                                        response=response)
                        if response.status_code >= 400:
                            raise FetchError(f"Source returned HTTP {response.status_code}")
                        if response.headers.get("content-encoding", "identity").lower() != "identity":
                            raise FetchError("Unexpected compressed HTTP response; identity encoding required")
                        remaining = min(max_bytes, self.limit - self.downloaded)
                        if self._content_length(response) > remaining:
                            raise DownloadLimit("Source response exceeds remaining download byte budget")
                        chunks = bytearray()
                        # Read raw bytes to prevent transparent decompression bombs.
                        stream = [response.content] if response.is_stream_consumed else response.iter_raw()
                        for chunk in stream:
                            self._charge(len(chunk))
                            if len(chunks) + len(chunk) > max_bytes or self.downloaded > self.limit:
                                raise DownloadLimit("Source response exceeds download byte budget")
                            chunks.extend(chunk)
                        data = bytes(chunks)
                        temporary = cached.with_suffix(".tmp")
                        temporary.write_bytes(data)
                        temporary.replace(cached)
                        sidecar.write_text(json.dumps({"sha256": hashlib.sha256(data).hexdigest(),
                                                      "bytes": len(data)}))
                        return data
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                if attempt == self.retries:
                    raise FetchError(f"Source request failed after {attempt + 1} attempt(s): {type(exc).__name__}") from exc
                self.sleep(min(2 ** attempt, 4))
        raise FetchError("Source returned no response")

    def json(self, url: str, *, max_bytes: int = 10_000_000):
        try:
            return json.loads(self.get(url, max_bytes=max_bytes))
        except (ValueError, UnicodeError) as exc:
            raise FetchError("Source returned invalid JSON") from exc

    @staticmethod
    def _content_length(response: httpx.Response) -> int:
        try:
            length = int(response.headers.get("content-length", "0"))
            if length < 0:
                raise ValueError("negative length")
            return length
        except ValueError as exc:
            raise FetchError("Invalid source Content-Length") from exc

    def download(self, url: str, destination: Path, *, max_bytes: int,
                 expected_size: int | None = None, expected_md5: str | None = None) -> Path:
        """Stream a large original asset to disk with durable budget accounting.

        Only a complete verified file is published. Interrupted bytes still cost
        budget; a retry starts a fresh temporary file. Existing assets are verified
        against their receipt and requested identity before reuse, never replaced.
        """
        self._validate_url(url)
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
            try:
                for redirect in range(6):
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
                            raise httpx.HTTPStatusError("Transient source response", request=response.request,
                                                       response=response)
                        if response.status_code != 200:
                            raise FetchError(f"Archive source returned HTTP {response.status_code}")
                        if response.headers.get("content-encoding", "identity").lower() != "identity":
                            raise FetchError("Unexpected compressed HTTP response; identity encoding required")
                        length = self._content_length(response)
                        if length > min(max_bytes, self.limit - self.downloaded):
                            raise DownloadLimit("Archive exceeds remaining download byte budget")
                        sha, md5, size = hashlib.sha256(), hashlib.md5(), 0
                        with temporary.open("wb") as handle:
                            stream = [response.content] if response.is_stream_consumed else response.iter_raw()
                            for chunk in stream:
                                self._charge(len(chunk))
                                size += len(chunk)
                                if size > max_bytes or self.downloaded > self.limit:
                                    raise DownloadLimit("Archive exceeds download byte budget")
                                handle.write(chunk)
                                sha.update(chunk)
                                md5.update(chunk)
                        actual = {"sha256": sha.hexdigest(), "md5": md5.hexdigest(), "bytes": size}
                        if length and length != size:
                            raise FetchError("Archive Content-Length mismatch")
                        validate(actual)
                        # Receipt first: a crash before rename leaves only a
                        # temporary payload, which the next attempt can replace.
                        from .storage import write_json
                        write_json(sidecar, actual | {"url": url})
                        temporary.replace(destination)
                        return destination
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                if attempt == self.retries:
                    raise FetchError(f"Archive request failed after {attempt + 1} attempt(s): {type(exc).__name__}") from exc
                self.sleep(min(2 ** attempt, 4))
            finally:
                temporary.unlink(missing_ok=True)
        raise FetchError("Archive source returned no response")
