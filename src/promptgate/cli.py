"""Typer + Rich CLI entry point for PromptGate."""

from __future__ import annotations

import asyncio
import os
import tempfile
import threading
import time
import webbrowser
from pathlib import Path
from typing import Annotated

import httpx
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from promptgate import __version__
from promptgate.config import load_config, resolve_default_config_path
from promptgate.models import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    UsageStats,
)
from promptgate.telemetry import TelemetryStore, compute_latency_stats

app = typer.Typer(
    name="promptgate",
    help="OpenAI-compatible AI Semantic Cache, Token Optimizer & Failover Gateway.",
    no_args_is_help=True,
)
console = Console()

_BENCH_PROMPTS: tuple[str, ...] = (
    # 3 unique technical queries (expected MISS on round 1)
    "Explain LRU cache in Python",
    "What is a circuit breaker pattern?",
    "Explain token bucket rate limiting",
    # 3 exact repeats (expected EXACT_HIT)
    "Explain LRU cache in Python",
    "What is a circuit breaker pattern?",
    "Explain token bucket rate limiting",
    # 3 paraphrased variants (expected SEMANTIC_HIT)
    "How does LRU caching work in Python?",
    "How does the circuit breaker pattern work?",
    "How does token bucket rate limiting work?",
)


def _resolve_db_path(db: Path | None) -> Path:
    if db is not None:
        return db.expanduser().resolve()
    env_path = os.environ.get("PROMPTGATE_DB_PATH")
    return Path(env_path or "promptgate.db").expanduser().resolve()


class _SimulatedUpstreamProvider:
    def __init__(self, delay_seconds: float, default_model: str) -> None:
        self.name = "simulated"
        self._delay_seconds = max(0.0, delay_seconds)
        self._default_model = default_model

    def is_configured(self) -> bool:
        return True

    async def complete(
        self,
        request: ChatCompletionRequest,
        model: str | None = None,
    ) -> ChatCompletionResponse:
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        chosen = model or (
            request.model if request.model and request.model != "auto" else self._default_model
        )
        return ChatCompletionResponse(
            id=f"bench-{int(time.time() * 1000)}",
            created=int(time.time()),
            model=chosen,
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatMessage(
                        role="assistant",
                        content="Simulated benchmark response demonstrating cache acceleration.",
                    ),
                )
            ],
            usage=UsageStats(prompt_tokens=24, completion_tokens=48, total_tokens=72),
        )


@app.command()
def version() -> None:
    """Print PromptGate version."""
    console.print(f"[bold cyan]promptgate[/bold cyan] v{__version__}")


@app.command()
def serve(
    host: Annotated[
        str,
        typer.Option("--host", help="Host interface to bind."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", "-p", min=1, max=65535, help="Port to bind."),
    ] = 8000,
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Optional path to gateway.yaml."),
    ] = None,
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Optional path to SQLite database."),
    ] = None,
    open_browser: Annotated[
        bool,
        typer.Option("--open/--no-open", help="Open dashboard URL automatically in a browser."),
    ] = False,
) -> None:
    """Launch the OpenAI-compatible PromptGate FastAPI gateway server."""
    import uvicorn

    from promptgate.server import create_app

    cfg_path = config.expanduser().resolve() if config else resolve_default_config_path()
    db_path = _resolve_db_path(db)

    try:
        cfg = load_config(config)
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    app_instance = create_app(cfg=cfg, db_path=db_path)
    dashboard_url = f"http://{host}:{port}"
    base_url = f"{dashboard_url}/v1"

    console.print(
        Panel(
            f"Dashboard URL: [bold cyan]{dashboard_url}[/bold cyan]\n"
            f"OpenAI Base URL: [bold green]{base_url}[/bold green]\n"
            f"Config Path: [dim]{cfg_path}[/dim]\n"
            f"SQLite DB: [dim]{db_path}[/dim]\n"
            "Press [bold]Ctrl+C[/bold] to stop.",
            title=f"PromptGate v{__version__}",
            border_style="cyan",
        )
    )

    if open_browser:
        timer = threading.Timer(0.8, lambda: webbrowser.open(dashboard_url))
        timer.daemon = True
        timer.start()

    uvicorn.run(app_instance, host=host, port=port, log_level="info")


@app.command()
def stats(
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Path to PromptGate SQLite database."),
    ] = None,
) -> None:
    """Display aggregated cache hit rates, token/cost savings, and latency percentiles."""
    db_path = _resolve_db_path(db)
    with TelemetryStore(db_path) as store:
        metrics = store.get_metrics()

    table = Table(title=f"PromptGate Telemetry Summary ({db_path.name})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="green")

    table.add_row("Total Requests", str(metrics.total_requests))
    table.add_row("Exact Hits", str(metrics.exact_hits))
    table.add_row("Semantic Hits", str(metrics.semantic_hits))
    table.add_row("Misses", str(metrics.misses))
    table.add_row("Rate Limited (429)", str(metrics.rate_limited))
    table.add_row("Errors (5xx)", str(metrics.errors))
    table.add_row("Cache Hit Rate", f"{metrics.cache_hit_rate_pct:.2f}%")
    table.add_row(
        "Tokens Used / Saved",
        f"{metrics.total_tokens_used:,} / {metrics.total_tokens_saved:,}",
    )
    table.add_row(
        "Cost Used / Saved (USD)",
        f"${metrics.total_cost_usd:.6f} / ${metrics.total_cost_saved_usd:.6f}",
    )
    table.add_row(
        "Overall Latency (p50 / p95 / p99)",
        (
            f"{metrics.overall_latency.p50_ms:.2f} / "
            f"{metrics.overall_latency.p95_ms:.2f} / "
            f"{metrics.overall_latency.p99_ms:.2f} ms"
        ),
    )
    table.add_row(
        "Cache Hit Latency (p50 / p95 / p99)",
        (
            f"{metrics.cache_hit_latency.p50_ms:.2f} / "
            f"{metrics.cache_hit_latency.p95_ms:.2f} / "
            f"{metrics.cache_hit_latency.p99_ms:.2f} ms"
        ),
    )
    table.add_row(
        "Upstream Latency (p50 / p95 / p99)",
        (
            f"{metrics.upstream_latency.p50_ms:.2f} / "
            f"{metrics.upstream_latency.p95_ms:.2f} / "
            f"{metrics.upstream_latency.p99_ms:.2f} ms"
        ),
    )

    console.print(table)


@app.command()
def bench(
    rounds: Annotated[
        int,
        typer.Option("--rounds", min=1, max=20, help="Number of 9-prompt benchmark rounds."),
    ] = 2,
    url: Annotated[
        str | None,
        typer.Option("--url", help="Live gateway URL (omit for in-process benchmark)."),
    ] = None,
    model: Annotated[
        str,
        typer.Option("--model", help="Model name sent with benchmark requests."),
    ] = "llama3.2:latest",
    simulate_latency_ms: Annotated[
        float,
        typer.Option(
            "--simulate-latency-ms",
            min=0.0,
            help="Simulated upstream latency (ms) in in-process mode.",
        ),
    ] = 150.0,
) -> None:
    """Run a benchmark comparing MISS, EXACT_HIT, and SEMANTIC_HIT latency and savings."""
    exact_hits = 0
    semantic_hits = 0
    misses = 0
    tokens_saved = 0
    upstream_latencies: list[float] = []
    cache_latencies: list[float] = []
    total_calls = 0

    def _record_response(status: str, saved_hdr: str, latency_ms: float) -> None:
        nonlocal exact_hits, semantic_hits, misses, tokens_saved, total_calls
        total_calls += 1
        try:
            tokens_saved += int(saved_hdr)
        except ValueError:
            pass
        if status == "EXACT_HIT":
            exact_hits += 1
            cache_latencies.append(latency_ms)
        elif status == "SEMANTIC_HIT":
            semantic_hits += 1
            cache_latencies.append(latency_ms)
        elif status == "MISS":
            misses += 1
            upstream_latencies.append(latency_ms)

    try:
        if url is None:
            from fastapi.testclient import TestClient

            from promptgate.server import create_app

            cfg = load_config()
            bench_cfg = cfg.model_copy(
                update={
                    "rate_limit": cfg.rate_limit.model_copy(update={"enabled": False}),
                    "routing": cfg.routing.model_copy(update={"failover_order": ["simulated"]}),
                }
            )
            fake_provider = _SimulatedUpstreamProvider(
                delay_seconds=simulate_latency_ms / 1000.0,
                default_model=model,
            )
            with tempfile.TemporaryDirectory() as tmp_dir:
                app_instance = create_app(
                    cfg=bench_cfg,
                    db_path=Path(tmp_dir) / "bench.db",
                    providers={"simulated": fake_provider},
                )
                with TestClient(app_instance) as client:
                    for _ in range(rounds):
                        for prompt in _BENCH_PROMPTS:
                            started = time.perf_counter()
                            resp = client.post(
                                "/v1/chat/completions",
                                json={
                                    "model": model,
                                    "messages": [{"role": "user", "content": prompt}],
                                    "temperature": 0.0,
                                },
                            )
                            elapsed_ms = (time.perf_counter() - started) * 1000.0
                            resp.raise_for_status()
                            _record_response(
                                resp.headers.get("X-PromptGate-Cache", "MISS"),
                                resp.headers.get("X-PromptGate-Tokens-Saved", "0"),
                                elapsed_ms,
                            )
        else:
            endpoint = f"{url.rstrip('/')}/v1/chat/completions"
            with httpx.Client(timeout=60.0) as client:
                for _ in range(rounds):
                    for prompt in _BENCH_PROMPTS:
                        started = time.perf_counter()
                        resp = client.post(
                            endpoint,
                            json={
                                "model": model,
                                "messages": [{"role": "user", "content": prompt}],
                                "temperature": 0.0,
                            },
                        )
                        elapsed_ms = (time.perf_counter() - started) * 1000.0
                        resp.raise_for_status()
                        _record_response(
                            resp.headers.get("X-PromptGate-Cache", "MISS"),
                            resp.headers.get("X-PromptGate-Tokens-Saved", "0"),
                            elapsed_ms,
                        )
    except Exception as exc:
        console.print(f"[bold red]Benchmark failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    cacheable = exact_hits + semantic_hits + misses
    hit_rate = ((exact_hits + semantic_hits) / cacheable * 100.0) if cacheable > 0 else 0.0
    up_stats = compute_latency_stats(upstream_latencies)
    ca_stats = compute_latency_stats(cache_latencies)
    speedup = (up_stats.avg_ms / ca_stats.avg_ms) if ca_stats.avg_ms > 0 else 0.0

    mode_label = "In-Process (Simulated)" if url is None else url
    table = Table(title=f"PromptGate Benchmark Summary — {mode_label}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="green")

    table.add_row("Total Calls", str(total_calls))
    table.add_row("Exact Hits (EXACT_HIT)", str(exact_hits))
    table.add_row("Semantic Hits (SEMANTIC_HIT)", str(semantic_hits))
    table.add_row("Misses (MISS)", str(misses))
    table.add_row("Hit Rate", f"{hit_rate:.2f}%")
    table.add_row("Tokens Saved", f"{tokens_saved:,}")
    table.add_row("Upstream Avg / p50", f"{up_stats.avg_ms:.2f} / {up_stats.p50_ms:.2f} ms")
    table.add_row("Cache Hit Avg / p50", f"{ca_stats.avg_ms:.2f} / {ca_stats.p50_ms:.2f} ms")
    table.add_row("Speedup Factor", f"{speedup:.1f}x")

    console.print(table)


if __name__ == "__main__":
    app()
