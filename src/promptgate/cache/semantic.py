"""SQLite-backed L2 semantic cache and unified TwoTierCache facade."""

from __future__ import annotations

import json
import sqlite3
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from promptgate.cache.embedder import Embedder, cosine_similarity
from promptgate.cache.exact import ExactLRUCache, build_exact_key
from promptgate.models import CacheEntrySummary, CacheHit, ChatCompletionResponse, ChatMessage

if sys.version_info >= (3, 11):
    from typing import Self
else:
    from typing_extensions import Self

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS semantic_cache (
    cache_key TEXT PRIMARY KEY,
    prompt_text TEXT NOT NULL,
    model TEXT NOT NULL,
    vector_json TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    hit_count INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_semantic_cache_model_expires
    ON semantic_cache(model, expires_at);
"""


def _epoch_to_iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _extract_prompt_text(messages: list[ChatMessage]) -> str:
    """Extract normalized user prompt text for semantic vector matching."""
    user_parts = [msg.content for msg in messages if msg.role.strip().lower() == "user"]
    if user_parts:
        return "\n".join(user_parts)
    return "\n".join(msg.content for msg in messages)


class SemanticCache:
    """Persistent SQLite L2 semantic cache scored by cosine similarity."""

    def __init__(
        self,
        db_path: Path | str,
        embedder: Embedder,
        threshold: float = 0.85,
        ttl_seconds: int = 3600,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0.")
        if ttl_seconds < 1:
            raise ValueError("ttl_seconds must be at least 1.")

        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.threshold = float(threshold)
        self.ttl_seconds = float(ttl_seconds)
        self._clock = clock or time.time
        self._lock = threading.Lock()

        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA_SQL)
        self._conn.commit()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def lookup(self, prompt_text: str, model: str) -> CacheHit | None:
        """Return the best matching non-expired semantic cache hit above threshold."""
        if not prompt_text.strip():
            return None

        query_vec = self.embedder.embed(prompt_text)
        if not query_vec:
            return None

        now = self._clock()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT cache_key, vector_json, response_json, hit_count
                FROM semantic_cache
                WHERE (model = ? OR model = 'any') AND expires_at > ?
                """,
                (model, now),
            ).fetchall()

            best_score = -1.0
            best_row: sqlite3.Row | None = None

            for row in rows:
                try:
                    stored_vec = json.loads(row["vector_json"])
                    score = cosine_similarity(query_vec, stored_vec)
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
                if score > best_score:
                    best_score = score
                    best_row = row

            if best_row is None or best_score < self.threshold:
                return None

            cache_key = str(best_row["cache_key"])
            new_hit_count = int(best_row["hit_count"]) + 1
            self._conn.execute(
                "UPDATE semantic_cache SET hit_count = ? WHERE cache_key = ?",
                (new_hit_count, cache_key),
            )
            self._conn.commit()

            response = ChatCompletionResponse.model_validate_json(best_row["response_json"])
            return CacheHit(
                hit_type="SEMANTIC_HIT",
                similarity=round(best_score, 6),
                response=response,
                cache_key=cache_key,
                hit_count=new_hit_count,
            )

    def store(
        self,
        cache_key: str,
        prompt_text: str,
        model: str,
        response: ChatCompletionResponse,
    ) -> None:
        """Embed prompt_text and upsert the cached completion into SQLite."""
        vector = self.embedder.embed(prompt_text)
        now = self._clock()
        expires_at = now + self.ttl_seconds
        vector_json = json.dumps(vector, separators=(",", ":"))
        response_json = response.model_dump_json()

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO semantic_cache (
                    cache_key, prompt_text, model, vector_json,
                    response_json, created_at, expires_at, hit_count
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(cache_key) DO UPDATE SET
                    prompt_text = excluded.prompt_text,
                    model = excluded.model,
                    vector_json = excluded.vector_json,
                    response_json = excluded.response_json,
                    created_at = excluded.created_at,
                    expires_at = excluded.expires_at
                """,
                (cache_key, prompt_text, model, vector_json, response_json, now, expires_at),
            )
            self._conn.commit()

    def list_entries(self, limit: int = 50) -> list[CacheEntrySummary]:
        """List recent cache entries for dashboard inspection."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT cache_key, prompt_text, model, hit_count, created_at, expires_at
                FROM semantic_cache
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        summaries: list[CacheEntrySummary] = []
        for row in rows:
            prompt = str(row["prompt_text"]).replace("\n", " ").strip()
            preview = prompt if len(prompt) <= 100 else f"{prompt[:97]}..."
            summaries.append(
                CacheEntrySummary(
                    cache_key=str(row["cache_key"]),
                    prompt_preview=preview,
                    model=str(row["model"]),
                    hit_count=int(row["hit_count"]),
                    created_at=_epoch_to_iso(float(row["created_at"])),
                    expires_at=_epoch_to_iso(float(row["expires_at"])),
                )
            )
        return summaries

    def purge(self) -> int:
        """Delete all entries from SQLite semantic_cache and return deleted row count."""
        with self._lock:
            cursor = self._conn.execute("DELETE FROM semantic_cache")
            self._conn.commit()
            return int(cursor.rowcount)


class TwoTierCache:
    """Unified L1 exact LRU + L2 semantic SQLite cache with L2->L1 hit promotion."""

    def __init__(
        self,
        exact_cache: ExactLRUCache,
        semantic_cache: SemanticCache | None = None,
    ) -> None:
        self.exact = exact_cache
        self.semantic = semantic_cache

    def lookup(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float = 0.7,
    ) -> CacheHit | None:
        """Check L1 exact cache, then L2 semantic cache (promoting L2 hits to L1)."""
        exact_key = build_exact_key(messages, model, temperature)
        l1_hit = self.exact.get(exact_key)
        if l1_hit is not None:
            return l1_hit

        if self.semantic is None:
            return None

        prompt_text = _extract_prompt_text(messages)
        l2_hit = self.semantic.lookup(prompt_text, model)
        if l2_hit is not None:
            self.exact.put(exact_key, l2_hit.response)
            return l2_hit

        return None

    def store(
        self,
        messages: list[ChatMessage],
        model: str,
        temperature: float,
        response: ChatCompletionResponse,
    ) -> str:
        """Store response in both L1 exact cache and L2 semantic cache (if configured)."""
        exact_key = build_exact_key(messages, model, temperature)
        self.exact.put(exact_key, response)
        if self.semantic is not None:
            prompt_text = _extract_prompt_text(messages)
            self.semantic.store(exact_key, prompt_text, model, response)
        return exact_key

    def purge(self) -> int:
        """Clear both cache tiers and return the count of removed persistent/in-memory entries."""
        l1_cleared = self.exact.clear()
        l2_cleared = self.semantic.purge() if self.semantic is not None else 0
        return l2_cleared if l2_cleared > 0 else l1_cleared
