"""Query caching — in-memory LRU cache for frequent graph queries."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import OrderedDict
from typing import Any

logger = logging.getLogger(__name__)


class QueryCache:
    """Simple in-memory LRU cache for graph query results."""

    def __init__(self, max_size: int = 512, ttl_seconds: int = 300):
        self._max_size = max_size
        self._ttl = ttl_seconds
        self._cache: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._hits = 0
        self._misses = 0

    def _make_key(self, query: str, params: dict[str, Any] | None = None) -> str:
        raw = query + (json.dumps(params, sort_keys=True, default=str) if params else "")
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, query: str, params: dict[str, Any] | None = None) -> Any | None:
        key = self._make_key(query, params)
        entry = self._cache.get(key)
        if entry is None:
            self._misses += 1
            return None
        ts, value = entry
        if time.time() - ts > self._ttl:
            self._cache.pop(key, None)
            self._misses += 1
            return None
        self._cache.move_to_end(key)
        self._hits += 1
        return value

    def put(self, query: str, params: dict[str, Any] | None, value: Any) -> None:
        key = self._make_key(query, params)
        self._cache[key] = (time.time(), value)
        self._cache.move_to_end(key)
        while len(self._cache) > self._max_size:
            self._cache.popitem(last=False)

    def invalidate(self, query: str | None = None, params: dict[str, Any] | None = None) -> None:
        if query is None:
            self._cache.clear()
        else:
            key = self._make_key(query, params)
            self._cache.pop(key, None)

    def stats(self) -> dict[str, Any]:
        total = self._hits + self._misses
        return {
            "size": len(self._cache),
            "max_size": self._max_size,
            "ttl_seconds": self._ttl,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self._hits / total, 3) if total > 0 else 0.0,
        }
