"""SQLite telemetry ledger, cost accounting, and p50/p95/p99 latency aggregation."""

from __future__ import annotations

import math
import sqlite3
import sys
import threading
from pathlib import Path

from promptgate.models import LatencyStats, MetricsSummary, ProviderConfig, TraceRecord

if sys.version_info >= (3, 11):
    from typing import Self
else:
    from typing_extensions import Self

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS request_traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    prompt_preview TEXT NOT NULL,
    cache_status TEXT NOT NULL CHECK(
        cache_status IN ('EXACT_HIT', 'SEMANTIC_HIT', 'MISS', 'RATE_LIMITED', 'ERROR')
    ),
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    tokens_saved INTEGER NOT NULL,
    estimated_cost_usd REAL NOT NULL,
    cost_saved_usd REAL NOT NULL,
    latency_ms REAL NOT NULL,
    status_code INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_request_traces_created_at
    ON request_traces(created_at DESC);
"""


def estimate_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    provider_cfg: ProviderConfig | None,
) -> float:
    """Compute USD cost from per-1M token rates in ProviderConfig."""
    if provider_cfg is None:
        return 0.0
    input_cost = (max(0, prompt_tokens) / 1_000_000.0) * provider_cfg.input_cost_per_1m_usd
    output_cost = (max(0, completion_tokens) / 1_000_000.0) * provider_cfg.output_cost_per_1m_usd
    return round(input_cost + output_cost, 8)


def _percentile(sorted_values: list[float], pct: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    weight = rank - low
    return sorted_values[low] + weight * (sorted_values[high] - sorted_values[low])


def compute_latency_stats(values: list[float]) -> LatencyStats:
    """Compute p50, p95, p99, and average latency in milliseconds."""
    if not values:
        return LatencyStats(p50_ms=0.0, p95_ms=0.0, p99_ms=0.0, avg_ms=0.0)

    ordered = sorted(float(v) for v in values)
    avg = sum(ordered) / len(ordered)
    return LatencyStats(
        p50_ms=round(_percentile(ordered, 50.0), 3),
        p95_ms=round(_percentile(ordered, 95.0), 3),
        p99_ms=round(_percentile(ordered, 99.0), 3),
        avg_ms=round(avg, 3),
    )


class TelemetryStore:
    """Thread-safe SQLite store recording every gateway request trace and aggregate KPIs."""

    def __init__(self, db_path: Path | str = "promptgate.db") -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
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

    def record(self, trace: TraceRecord) -> int:
        """Persist a single TraceRecord and return its auto-assigned row ID."""
        with self._lock:
            cursor = self._conn.execute(
                """
                INSERT INTO request_traces (
                    request_id, created_at, prompt_preview, cache_status,
                    provider, model, prompt_tokens, completion_tokens,
                    tokens_saved, estimated_cost_usd, cost_saved_usd,
                    latency_ms, status_code
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.request_id,
                    trace.created_at,
                    trace.prompt_preview,
                    trace.cache_status,
                    trace.provider,
                    trace.model,
                    trace.prompt_tokens,
                    trace.completion_tokens,
                    trace.tokens_saved,
                    trace.estimated_cost_usd,
                    trace.cost_saved_usd,
                    trace.latency_ms,
                    trace.status_code,
                ),
            )
            self._conn.commit()
            return int(cursor.lastrowid)

    def list_traces(self, limit: int = 50) -> list[TraceRecord]:
        """Return newest traces first, capped at limit."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT *
                FROM request_traces
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [TraceRecord(**dict(row)) for row in rows]

    def get_metrics(self) -> MetricsSummary:
        """Aggregate request counts, cache hit rate %, token/cost savings, and latency stats."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    cache_status,
                    prompt_tokens,
                    completion_tokens,
                    tokens_saved,
                    estimated_cost_usd,
                    cost_saved_usd,
                    latency_ms
                FROM request_traces
                """
            ).fetchall()

        exact_hits = 0
        semantic_hits = 0
        misses = 0
        rate_limited = 0
        errors = 0
        total_tokens_used = 0
        total_tokens_saved = 0
        total_cost_usd = 0.0
        total_cost_saved_usd = 0.0

        all_latencies: list[float] = []
        hit_latencies: list[float] = []
        upstream_latencies: list[float] = []

        for row in rows:
            status = str(row["cache_status"])
            latency = float(row["latency_ms"])
            all_latencies.append(latency)

            if status == "EXACT_HIT":
                exact_hits += 1
                hit_latencies.append(latency)
            elif status == "SEMANTIC_HIT":
                semantic_hits += 1
                hit_latencies.append(latency)
            elif status == "MISS":
                misses += 1
                upstream_latencies.append(latency)
            elif status == "RATE_LIMITED":
                rate_limited += 1
            elif status == "ERROR":
                errors += 1

            total_tokens_used += int(row["prompt_tokens"]) + int(row["completion_tokens"])
            total_tokens_saved += int(row["tokens_saved"])
            total_cost_usd += float(row["estimated_cost_usd"])
            total_cost_saved_usd += float(row["cost_saved_usd"])

        cacheable = exact_hits + semantic_hits + misses
        hit_rate = (
            round(((exact_hits + semantic_hits) / cacheable) * 100.0, 2)
            if cacheable > 0
            else 0.0
        )

        return MetricsSummary(
            total_requests=len(rows),
            exact_hits=exact_hits,
            semantic_hits=semantic_hits,
            misses=misses,
            rate_limited=rate_limited,
            errors=errors,
            cache_hit_rate_pct=hit_rate,
            total_tokens_used=total_tokens_used,
            total_tokens_saved=total_tokens_saved,
            total_cost_usd=round(total_cost_usd, 8),
            total_cost_saved_usd=round(total_cost_saved_usd, 8),
            overall_latency=compute_latency_stats(all_latencies),
            cache_hit_latency=compute_latency_stats(hit_latencies),
            upstream_latency=compute_latency_stats(upstream_latencies),
        )

    def clear(self) -> int:
        """Delete all recorded traces and return deleted row count."""
        with self._lock:
            cursor = self._conn.execute("DELETE FROM request_traces")
            self._conn.commit()
            return int(cursor.rowcount)
