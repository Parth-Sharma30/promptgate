"""Tests for CircuitBreaker, complexity classification, and async multi-provider failover."""

from __future__ import annotations

import asyncio

import pytest

from promptgate.models import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    CircuitBreakerConfig,
    GatewayConfig,
    ProviderConfig,
    RoutingConfig,
    UsageStats,
)
from promptgate.routing import CircuitBreaker, ComplexityRouter, ProviderError
from promptgate.routing.router import classify_complexity


class _FakeProvider:
    def __init__(
        self,
        name: str,
        configured: bool = True,
        error: Exception | None = None,
        reply: str = "ok",
    ) -> None:
        self.name = name
        self._configured = configured
        self._error = error
        self._reply = reply
        self.call_count = 0

    def is_configured(self) -> bool:
        return self._configured

    async def complete(
        self,
        request: ChatCompletionRequest,
        model: str | None = None,
    ) -> ChatCompletionResponse:
        self.call_count += 1
        if self._error is not None:
            raise self._error
        chosen = model or f"{self.name}-default"
        return ChatCompletionResponse(
            id=f"resp-{self.name}",
            created=1_700_000_000,
            model=chosen,
            choices=[
                ChatChoice(index=0, message=ChatMessage(role="assistant", content=self._reply))
            ],
            usage=UsageStats(prompt_tokens=8, completion_tokens=12, total_tokens=20),
        )


def _test_config() -> GatewayConfig:
    return GatewayConfig(
        circuit_breaker=CircuitBreakerConfig(failure_threshold=3, recovery_timeout_seconds=30.0),
        routing=RoutingConfig(
            failover_order=["ollama", "gemini", "groq"],
            simple_prompt_max_chars=280,
            providers={
                "ollama": ProviderConfig(default_model="llama3.2:latest"),
                "gemini": ProviderConfig(default_model="gemini-3.1-flash-lite"),
                "groq": ProviderConfig(default_model="openai/gpt-oss-120b"),
            },
        ),
    )


def test_circuit_breaker_full_lifecycle() -> None:
    now = [100.0]
    cb = CircuitBreaker(failure_threshold=3, recovery_timeout_seconds=30.0, clock=lambda: now[0])

    assert cb.state == "CLOSED"
    assert cb.can_execute() is True

    cb.record_failure()
    cb.record_failure()
    assert cb.state == "CLOSED"
    assert cb.consecutive_failures == 2

    cb.record_failure()
    assert cb.state == "OPEN"
    assert cb.can_execute() is False
    assert cb.total_failures == 3

    # Still inside recovery cooldown -> remains OPEN
    now[0] += 15.0
    assert cb.can_execute() is False
    assert cb.state == "OPEN"

    # Cooldown elapsed -> transitions to HALF_OPEN
    now[0] += 15.0
    assert cb.can_execute() is True
    assert cb.state == "HALF_OPEN"

    # Failure in HALF_OPEN immediately re-opens circuit
    cb.record_failure()
    assert cb.state == "OPEN"
    assert cb.can_execute() is False

    # Wait another cooldown -> HALF_OPEN -> success closes circuit
    now[0] += 30.0
    assert cb.can_execute() is True
    assert cb.state == "HALF_OPEN"
    cb.record_success()
    assert cb.state == "CLOSED"
    assert cb.consecutive_failures == 0
    assert cb.total_calls == 5


def test_classify_complexity() -> None:
    assert classify_complexity([ChatMessage(role="user", content="Hi, what is HTTP?")]) == "simple"
    assert (
        classify_complexity([ChatMessage(role="user", content="```python\nprint(1)\n```")])
        == "complex"
    )
    assert (
        classify_complexity([ChatMessage(role="user", content="Architect a distributed cache")])
        == "complex"
    )
    assert classify_complexity([ChatMessage(role="user", content="x" * 300)]) == "complex"


def test_router_select_chain_prefers_local_for_simple_and_cloud_for_complex() -> None:
    cfg = _test_config()
    providers = {
        "ollama": _FakeProvider("ollama"),
        "gemini": _FakeProvider("gemini"),
        "groq": _FakeProvider("groq"),
    }
    router = ComplexityRouter(cfg, providers)

    assert router.select_chain("simple") == ["ollama", "gemini", "groq"]
    assert router.select_chain("complex") == ["gemini", "groq", "ollama"]
    assert router.select_chain("simple", requested_provider="groq") == [
        "groq",
        "ollama",
        "gemini",
    ]


def test_router_failover_on_429() -> None:
    cfg = _test_config()
    ollama = _FakeProvider("ollama", error=ProviderError("rate limited", "ollama", status_code=429))
    gemini = _FakeProvider("gemini", reply="fallback-ok")
    router = ComplexityRouter(cfg, {"ollama": ollama, "gemini": gemini})

    req = ChatCompletionRequest(messages=[ChatMessage(role="user", content="Say hello")])
    res = asyncio.run(router.route(req))

    assert res.provider == "gemini"
    assert res.model == "gemini-3.1-flash-lite"
    assert res.complexity == "simple"
    assert res.failover_attempts == 1
    assert ollama.call_count == 1
    assert gemini.call_count == 1


def test_router_skips_open_circuit_immediately() -> None:
    now = [0.0]
    cfg = _test_config()
    ollama = _FakeProvider("ollama", error=ProviderError("down", "ollama", status_code=503))
    gemini = _FakeProvider("gemini", reply="healthy")
    router = ComplexityRouter(cfg, {"ollama": ollama, "gemini": gemini}, clock=lambda: now[0])
    req = ChatCompletionRequest(messages=[ChatMessage(role="user", content="ping")])

    # Trip ollama circuit (3 failures)
    for _ in range(3):
        res = asyncio.run(router.route(req))
        assert res.provider == "gemini"

    assert ollama.call_count == 3

    # 4th call must skip OPEN ollama without calling it
    res4 = asyncio.run(router.route(req))
    assert res4.provider == "gemini"
    assert res4.failover_attempts == 0
    assert ollama.call_count == 3

    statuses = {s.name: s for s in router.get_statuses()}
    assert statuses["ollama"].state == "OPEN"
    assert statuses["ollama"].available is False
    assert statuses["gemini"].state == "CLOSED"
    assert statuses["gemini"].available is True


def test_router_all_providers_failing_raises_provider_error() -> None:
    cfg = _test_config()
    ollama = _FakeProvider("ollama", error=ProviderError("fail1", "ollama", status_code=500))
    gemini = _FakeProvider("gemini", error=ProviderError("fail2", "gemini", status_code=502))
    router = ComplexityRouter(cfg, {"ollama": ollama, "gemini": gemini})
    req = ChatCompletionRequest(messages=[ChatMessage(role="user", content="hello")])

    with pytest.raises(ProviderError, match="All upstream providers failed"):
        asyncio.run(router.route(req))
