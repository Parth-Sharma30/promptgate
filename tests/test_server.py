"""End-to-end API tests for PromptGate's OpenAI-compatible FastAPI gateway server."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from promptgate import __version__
from promptgate.models import (
    CacheConfig,
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    GatewayConfig,
    ProviderConfig,
    RateLimitConfig,
    RoutingConfig,
    UsageStats,
)
from promptgate.routing import ProviderError
from promptgate.server import create_app


class _MockUpstream:
    def __init__(self, name: str = "ollama", error: Exception | None = None) -> None:
        self.name = name
        self._error = error
        self.calls = 0

    def is_configured(self) -> bool:
        return True

    async def complete(
        self,
        request: ChatCompletionRequest,
        model: str | None = None,
    ) -> ChatCompletionResponse:
        self.calls += 1
        if self._error is not None:
            raise self._error
        return ChatCompletionResponse(
            id=f"mock-{self.calls}",
            created=1_700_000_000,
            model=model or "llama3.2:latest",
            choices=[
                ChatChoice(
                    index=0,
                    message=ChatMessage(
                        role="assistant",
                        content="LRU cache evicts the least recently used entry in O(1).",
                    ),
                )
            ],
            usage=UsageStats(prompt_tokens=15, completion_tokens=25, total_tokens=40),
        )


def _gateway_cfg(burst: int = 10, threshold: float = 0.70) -> GatewayConfig:
    return GatewayConfig(
        rate_limit=RateLimitConfig(enabled=True, requests_per_minute=60, burst_capacity=burst),
        cache=CacheConfig(
            enabled=True,
            exact_max_entries=100,
            ttl_seconds=3600,
            semantic_enabled=True,
            semantic_threshold=threshold,
            embedder="local_tfidf",
        ),
        routing=RoutingConfig(
            failover_order=["ollama"],
            simple_prompt_max_chars=280,
            providers={
                "ollama": ProviderConfig(
                    default_model="llama3.2:latest",
                    input_cost_per_1m_usd=0.0,
                    output_cost_per_1m_usd=0.0,
                ),
                "gemini": ProviderConfig(
                    default_model="gemini-3.1-flash-lite",
                    input_cost_per_1m_usd=0.10,
                    output_cost_per_1m_usd=0.40,
                ),
            },
        ),
    )


def test_full_cache_pipeline_and_observability_endpoints(tmp_path: Path) -> None:
    mock = _MockUpstream("ollama")
    app = create_app(
        cfg=_gateway_cfg(),
        db_path=tmp_path / "gw.db",
        providers={"ollama": mock},
    )

    with TestClient(app) as client:
        # Root fallback page works
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "PromptGate" in r_root.text

        # 1. First request -> MISS
        r1 = client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Explain LRU cache in Python"}],
                "temperature": 0.2,
            },
        )
        assert r1.status_code == 200
        assert r1.headers["X-PromptGate-Cache"] == "MISS"
        assert r1.headers["X-PromptGate-Provider"] == "ollama"
        assert r1.headers["X-PromptGate-Complexity"] == "simple"
        assert mock.calls == 1

        # 2. Second identical request -> EXACT_HIT (upstream NOT called)
        r2 = client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Explain LRU cache in Python"}],
                "temperature": 0.2,
            },
        )
        assert r2.status_code == 200
        assert r2.headers["X-PromptGate-Cache"] == "EXACT_HIT"
        assert r2.headers["X-PromptGate-Provider"] == "cache"
        assert int(r2.headers["X-PromptGate-Tokens-Saved"]) > 0
        assert mock.calls == 1

        # 3. Third paraphrased request -> SEMANTIC_HIT (upstream STILL 1)
        r3 = client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "How does LRU caching work in Python?"}],
                "temperature": 0.2,
            },
        )
        assert r3.status_code == 200
        assert r3.headers["X-PromptGate-Cache"] == "SEMANTIC_HIT"
        assert float(r3.headers["X-PromptGate-Similarity"]) >= 0.70
        assert mock.calls == 1

        # 4. Cache bypass calls upstream explicitly
        r4 = client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Explain LRU cache in Python"}],
                "temperature": 0.2,
                "extra_cache_bypass": True,
            },
        )
        assert r4.status_code == 200
        assert r4.headers["X-PromptGate-Cache"] == "MISS"
        assert mock.calls == 2

        # Health endpoint
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["version"] == __version__
        assert health["embedder"] == "local_tfidf"
        assert len(health["providers"]) == 1

        # Metrics endpoint
        metrics = client.get("/api/metrics").json()
        assert metrics["total_requests"] == 4
        assert metrics["exact_hits"] == 1
        assert metrics["semantic_hits"] == 1
        assert metrics["misses"] == 2
        assert metrics["cache_hit_rate_pct"] == 50.0

        # Traces endpoint
        traces = client.get("/api/traces?limit=10").json()
        assert len(traces) == 4
        assert traces[0]["cache_status"] == "MISS"

        # Cache inspect + purge
        cache_entries = client.get("/api/cache?limit=10").json()
        assert len(cache_entries) == 1
        purge_res = client.delete("/api/cache").json()
        assert purge_res["deleted"] == 1
        assert client.get("/api/cache").json() == []

        # Traces clear
        del_traces = client.delete("/api/traces").json()
        assert del_traces["deleted"] == 4
        assert client.get("/api/traces").json() == []


def test_rate_limit_429_and_upstream_503(tmp_path: Path) -> None:
    now = [1_700_000_000.0]
    failing_mock = _MockUpstream(
        "ollama",
        error=ProviderError("connection refused", "ollama", status_code=503),
    )
    app = create_app(
        cfg=_gateway_cfg(burst=1),
        db_path=tmp_path / "rl.db",
        providers={"ollama": failing_mock},
        clock=lambda: now[0],
    )

    with TestClient(app) as client:
        # 1st call passes rate limit, hits failing upstream -> 503
        r1 = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hello"}]},
        )
        assert r1.status_code == 503
        assert r1.headers["X-PromptGate-Cache"] == "ERROR"

        # 2nd immediate call hits rate limit -> 429 with Retry-After
        r2 = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hello again"}]},
        )
        assert r2.status_code == 429
        assert "Retry-After" in r2.headers
        assert int(r2.headers["Retry-After"]) >= 1

        metrics = client.get("/api/metrics").json()
        assert metrics["errors"] == 1
        assert metrics["rate_limited"] == 1


def test_root_serves_full_dashboard_html(tmp_path: Path) -> None:
    app = create_app(
        cfg=_gateway_cfg(),
        db_path=tmp_path / "ui.db",
        providers={"ollama": _MockUpstream("ollama")},
    )
    with TestClient(app) as client:
        res = client.get("/")
        assert res.status_code == 200
        assert "text/html" in res.headers["content-type"]
        assert "PromptGate" in res.text
        assert "/v1/chat/completions" in res.text
        assert "/api/metrics" in res.text
        assert "Overview &amp; Traces" in res.text
        assert "Live Playground" in res.text
        assert "Semantic Cache" in res.text
        assert "Circuit Breakers &amp; Routing" in res.text
