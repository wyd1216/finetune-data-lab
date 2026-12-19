"""Thread-safe, context-scoped LRU cache for verified image inspection metadata."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import os
from pathlib import Path
from threading import RLock

DEFAULT_MAXSIZE = 4096

StatSignature = tuple[int, int, int, int, int]
CacheKey = tuple[str, int, int, int, int, int, bool]


def stat_signature(st: os.stat_result) -> StatSignature:
    """Return the filesystem identity tuple used to detect image changes."""
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def key_from_stat(resolved: str | Path, st: os.stat_result, *, native_gray16: bool = False) -> CacheKey:
    """Build a cache key from a canonical resolved path and its stat result."""
    return (str(resolved), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, bool(native_gray16))


def key_for(path: str | Path, *, native_gray16: bool = False) -> CacheKey:
    """Resolve ``path`` strictly and return its cache key (propagating ``OSError``)."""
    resolved = os.path.realpath(path, strict=True)
    return key_from_stat(resolved, os.stat(resolved), native_gray16=native_gray16)


class ImageInspectionCache:
    """Bounded thread-safe LRU cache holding only successful inspection dicts."""

    def __init__(self, maxsize: int = DEFAULT_MAXSIZE) -> None:
        if type(maxsize) is not int or maxsize <= 0:
            raise ValueError("maxsize must be a positive int")
        self.maxsize = maxsize
        self._entries: OrderedDict[CacheKey, dict] = OrderedDict()
        self._lock = RLock()
        self._hits = 0
        self._misses = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._entries

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    def get(self, key: CacheKey, expected_sha256: str | None = None) -> dict | None:
        """Return a shallow copy of a cached inspection dict, verifying ``expected_sha256``."""
        with self._lock:
            cached = self._entries.get(key)
            if cached is None:
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            result = dict(cached)
        if expected_sha256 is not None and result["sha256"] != expected_sha256:
            raise ValueError("image hash mismatch")
        return result

    def put(self, key: CacheKey, value: dict) -> None:
        """Insert a shallow copy of a successful inspection dict and evict LRU entries."""
        if not isinstance(value, dict) or "sha256" not in value:
            raise ValueError("cache value must be an inspection dict with sha256")
        copy = dict(value)
        with self._lock:
            self._entries[key] = copy
            self._entries.move_to_end(key)
            while len(self._entries) > self.maxsize:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0


_CACHE_VAR: ContextVar[ImageInspectionCache | None] = ContextVar(
    "finetune_data_lab_image_inspection_cache", default=None
)


def current_cache() -> ImageInspectionCache | None:
    """Return the active context-local image inspection cache, if any."""
    return _CACHE_VAR.get()


@contextmanager
def inspection_cache(maxsize: int = DEFAULT_MAXSIZE) -> Iterator[ImageInspectionCache]:
    """Activate a fresh bounded image inspection cache for the current context."""
    cache = ImageInspectionCache(maxsize=maxsize)
    token = _CACHE_VAR.set(cache)
    try:
        yield cache
    finally:
        _CACHE_VAR.reset(token)


@contextmanager
def disable_inspection_cache() -> Iterator[None]:
    """Temporarily disable caching so verification performs cold independent decodes."""
    token = _CACHE_VAR.set(None)
    try:
        yield
    finally:
        _CACHE_VAR.reset(token)
