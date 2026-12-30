"""Tests for SQLite telemetry ledger, USD cost accounting, and latency percentiles."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from promptgate.models import ProviderConfig, TraceRecord
from promptgate.telemetry import TelemetryStore, compute_latency_stats, estimate_cost_usd


def test_estimate_cost_usd_pricing() -> None:
    ollama_cfg = ProviderConfig(
        default_model="llama3.2:latest",
        input_cost_per_1m_usd=0.0,
        output_cost_per_1m_usd=0.0,
    )
    gemini_cfg = ProviderConfig(
        default_model="gemini-3.1-flash-lite",
        input_cost_per_1m_usd=0.10,
        output_cost_per_1m_usd=0.40,
    )
    groq_cfg = ProviderConfig(
        default_model="openai/gpt-oss-120b",
        input_cost_per_1m_usd=0.15,
        output_cost_per_1m_usd=0.60,
    )

    assert estimate_cost_usd(500_000, 250_000, None) == 0.0
    assert estimate_cost_usd(500_000, 250_000, ollama_cfg) == 0.0
    assert estimate_cost_usd(1_000_000, 500_000, gemini_cfg) == pytest.approx(0.30)
    assert estimate_cost_usd(1_000_000, 1_000_000, groq_cfg) == pytest.approx(0.75)


def test_compute_latency_stats_empty_single_and_distribution() -> None:
    empty = compute_latency_stats([])
    assert empty.p50_ms == 0.0
    assert empty.p95_ms == 0.0
    assert empty.p99_ms == 0.0
    assert empty.avg_ms == 0.0

    single = compute_latency_stats([42.5])
    assert single.p50_ms == 42.5
    assert single.p95_ms == 42.5
    assert single.p99_ms == 42.5
    assert single.avg_ms == 42.5

    sorted_vals = [float(i) for i in range(1, 101)]
    shuffled_vals = list(sorted_vals)
    random.Random(123).shuffle(shuffled_vals)

    s_stats = compute_latency_stats(sorted_vals)
    u_stats = compute_latency_stats(shuffled_vals)

    assert s_stats == u_stats
    assert s_stats.p50_ms == pytest.approx(50.5)
    assert s_stats.p95_ms == pytest.approx(95.05)
    assert s_stats.p99_ms == pytest.approx(99.01)
    assert s_stats.avg_ms == pytest.approx(50.5)


def test_telemetry_store_record_metrics_order_and_clear(tmp_path: Path) -> None:
    db_path = tmp_path / "telemetry.db"
    with TelemetryStore(db_path) as store:
        # Empty DB metrics must guard against division by zero
        empty_metrics = store.get_metrics()
        assert empty_metrics.total_requests == 0
        assert empty_metrics.cache_hit_rate_pct == 0.0

        traces = [
            TraceRecord(
                request_id="req-1",
                created_at="2026-12-30T10:00:01+00:00",
                prompt_preview="Explain LRU cache",
                cache_status="MISS",
                provider="gemini",
                model="gemini-3.1-flash-lite",
                prompt_tokens=100,
                completion_tokens=200,
                tokens_saved=10,
                estimated_cost_usd=0.00009,
                cost_saved_usd=0.000001,
                latency_ms=1000.0,
                status_code=200,
            ),
            TraceRecord(
                request_id="req-2",
                created_at="2026-12-30T10:00:02+00:00",
                prompt_preview="Explain LRU cache",
                cache_status="EXACT_HIT",
                provider="cache",
                model="gemini-3.1-flash-lite",
                prompt_tokens=0,
                completion_tokens=0,
                tokens_saved=300,
                estimated_cost_usd=0.0,
                cost_saved_usd=0.00009,
                latency_ms=1.0,
                status_code=200,
            ),
            TraceRecord(
                request_id="req-3",
                created_at="2026-12-30T10:00:03+00:00",
                prompt_preview="How does LRU caching work?",
                cache_status="SEMANTIC_HIT",
                provider="cache",
                model="gemini-3.1-flash-lite",
                prompt_tokens=0,
                completion_tokens=0,
                tokens_saved=300,
                estimated_cost_usd=0.0,
                cost_saved_usd=0.00009,
                latency_ms=5.0,
                status_code=200,
            ),
            TraceRecord(
                request_id="req-4",
                created_at="2026-12-30T10:00:04+00:00",
                prompt_preview="Spam request",
                cache_status="RATE_LIMITED",
                provider="gateway",
                model="auto",
                prompt_tokens=0,
                completion_tokens=0,
                tokens_saved=0,
                estimated_cost_usd=0.0,
                cost_saved_usd=0.0,
                latency_ms=0.5,
                status_code=429,
            ),
            TraceRecord(
                request_id="req-5",
                created_at="2026-12-30T10:00:05+00:00",
                prompt_preview="Failing upstream",
                cache_status="ERROR",
                provider="router",
                model="auto",
                prompt_tokens=0,
                completion_tokens=0,
                tokens_saved=0,
                estimated_cost_usd=0.0,
                cost_saved_usd=0.0,
                latency_ms=250.0,
                status_code=502,
            ),
        ]

        ids = [store.record(t) for t in traces]
        assert len(ids) == 5
        assert all(i > 0 for i in ids)

        listed = store.list_traces(limit=3)
        assert [t.request_id for t in listed] == ["req-5", "req-4", "req-3"]

        metrics = store.get_metrics()
        assert metrics.total_requests == 5
        assert metrics.exact_hits == 1
        assert metrics.semantic_hits == 1
        assert metrics.misses == 1
        assert metrics.rate_limited == 1
        assert metrics.errors == 1
        # (1 + 1) / (1 + 1 + 1) * 100 = 66.67%
        assert metrics.cache_hit_rate_pct == pytest.approx(66.67)
        assert metrics.total_tokens_used == 300
        assert metrics.total_tokens_saved == 610
        assert metrics.total_cost_usd == pytest.approx(0.00009)
        assert metrics.total_cost_saved_usd == pytest.approx(0.000181)
        assert metrics.cache_hit_latency.avg_ms == pytest.approx(3.0)
        assert metrics.upstream_latency.avg_ms == pytest.approx(1000.0)
        assert metrics.overall_latency.p50_ms == pytest.approx(5.0)

        deleted = store.clear()
        assert deleted == 5
        assert store.list_traces() == []
        assert store.get_metrics().total_requests == 0
