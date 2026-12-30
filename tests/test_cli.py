"""CLI tests for promptgate version, stats, and in-process bench commands."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from promptgate import __version__
from promptgate.cli import app
from promptgate.models import TraceRecord
from promptgate.telemetry import TelemetryStore


def test_cli_version() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["version"])
    assert res.exit_code == 0
    assert __version__ in res.output


def test_cli_stats_empty_and_populated(tmp_path: Path) -> None:
    runner = CliRunner()
    db_path = tmp_path / "stats.db"

    r_empty = runner.invoke(app, ["stats", "--db", str(db_path)])
    assert r_empty.exit_code == 0
    assert "Total Requests" in r_empty.output
    assert "0.00%" in r_empty.output

    with TelemetryStore(db_path) as store:
        store.record(
            TraceRecord(
                request_id="t-1",
                created_at="2026-12-30T12:00:00+00:00",
                prompt_preview="Explain LRU cache",
                cache_status="MISS",
                provider="gemini",
                model="gemini-3.1-flash-lite",
                prompt_tokens=100,
                completion_tokens=100,
                tokens_saved=0,
                estimated_cost_usd=0.00005,
                cost_saved_usd=0.0,
                latency_ms=420.0,
                status_code=200,
            )
        )
        store.record(
            TraceRecord(
                request_id="t-2",
                created_at="2026-12-30T12:00:01+00:00",
                prompt_preview="Explain LRU cache",
                cache_status="EXACT_HIT",
                provider="cache",
                model="gemini-3.1-flash-lite",
                prompt_tokens=0,
                completion_tokens=0,
                tokens_saved=200,
                estimated_cost_usd=0.0,
                cost_saved_usd=0.00005,
                latency_ms=2.0,
                status_code=200,
            )
        )

    r_pop = runner.invoke(app, ["stats", "--db", str(db_path)])
    assert r_pop.exit_code == 0
    assert "50.00%" in r_pop.output
    assert "200" in r_pop.output


def test_cli_bench_in_process() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["bench", "--rounds", "1", "--simulate-latency-ms", "5"])
    assert res.exit_code == 0
    assert "EXACT" in res.output
    assert "SEMANTIC" in res.output
    assert "Speedup" in res.output
    assert "66.67%" in res.output
