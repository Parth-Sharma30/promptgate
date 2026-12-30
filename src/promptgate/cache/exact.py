"""O(1) thread-safe in-memory exact LRU cache with lazy TTL expiry."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable

from promptgate.models import CacheHit, ChatCompletionResponse, ChatMessage


def build_exact_key(messages: list[ChatMessage], model: str, temperature: float) -> str:
    """Compute a deterministic SHA-256 key from canonicalized messages, model, and temperature."""
    payload = {
        "model": model.strip().lower(),
        "temperature": round(float(temperature), 6),
        "messages": [
            {"role": msg.role.strip().lower(), "content": msg.content}
            for msg in messages
        ],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ExactLRUCache:
    """Thread-safe OrderedDict LRU cache with lazy TTL expiration."""

    def __init__(
        self,
        max_entries: int = 1000,
        ttl_seconds: int = 3600,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1.")
        if ttl_seconds < 1:
            raise ValueError("ttl_seconds must be at least 1.")

        self._max_entries = max_entries
        self._ttl_seconds = float(ttl_seconds)
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[ChatCompletionResponse, float, int]] = OrderedDict()

    def get(self, key: str) -> CacheHit | None:
        """Fetch an entry in O(1), lazily expiring stale items and refreshing LRU order."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None

            response, expires_at, hit_count = entry
            now = self._clock()
            if now >= expires_at:
                del self._entries[key]
                return None

            new_hits = hit_count + 1
            self._entries[key] = (response, expires_at, new_hits)
            self._entries.move_to_end(key)
            return CacheHit(
                hit_type="EXACT_HIT",
                similarity=1.0,
                response=response.model_copy(deep=True),
                cache_key=key,
                hit_count=new_hits,
            )

    def put(self, key: str, response: ChatCompletionResponse) -> None:
        """Insert or update an entry in O(1), evicting the LRU entry when at capacity."""
        with self._lock:
            now = self._clock()
            expires_at = now + self._ttl_seconds
            stored = response.model_copy(deep=True)

            if key in self._entries:
                self._entries[key] = (stored, expires_at, 0)
                self._entries.move_to_end(key)
                return

            while len(self._entries) >= self._max_entries:
                self._entries.popitem(last=False)

            self._entries[key] = (stored, expires_at, 0)

    def clear(self) -> int:
        """Remove all entries and return the number removed."""
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
            return count

    def size(self) -> int:
        """Return the number of non-expired entries currently stored."""
        with self._lock:
            now = self._clock()
            expired_keys = [k for k, (_, exp, _) in self._entries.items() if now >= exp]
            for key in expired_keys:
                del self._entries[key]
            return len(self._entries)
