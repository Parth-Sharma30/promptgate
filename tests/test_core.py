"""Core unit tests for PromptGate config, rate limiter, and prompt trimmer."""

from __future__ import annotations

from pathlib import Path

import pytest

from promptgate.config import load_config
from promptgate.models import ChatMessage, TrimmerConfig
from promptgate.ratelimit import TokenBucketRateLimiter
from promptgate.trimmer import estimate_tokens, trim_messages

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config" / "gateway.yaml"


def test_load_default_gateway_config() -> None:
    cfg = load_config(REPO_CONFIG)
    assert cfg.rate_limit.enabled is True
    assert cfg.rate_limit.requests_per_minute == 60
    assert cfg.rate_limit.burst_capacity == 10
    assert cfg.trimmer.max_history_messages == 12
    assert cfg.cache.embedder == "local_tfidf"
    assert cfg.circuit_breaker.failure_threshold == 3
    assert "ollama" in cfg.routing.providers
    assert cfg.routing.failover_order == ["ollama", "gemini", "groq"]


def test_load_config_missing_and_invalid_yaml(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(TypeError, match="YAML mapping"):
        load_config(bad_yaml)


def test_rate_limiter_burst_exhaustion_and_refill() -> None:
    now = [100.0]

    def fake_clock() -> float:
        return now[0]

    # 60 RPM => 1 token/second, burst capacity 2
    limiter = TokenBucketRateLimiter(
        requests_per_minute=60,
        burst_capacity=2,
        clock=fake_clock,
    )

    d1 = limiter.allow("client-a")
    assert d1.allowed is True
    assert d1.remaining == pytest.approx(1.0)
    assert d1.retry_after_seconds == 0.0

    d2 = limiter.allow("client-a")
    assert d2.allowed is True
    assert d2.remaining == pytest.approx(0.0)

    d3 = limiter.allow("client-a")
    assert d3.allowed is False
    assert d3.retry_after_seconds == pytest.approx(1.0)

    # Advance 0.5s -> still short of 1 token
    now[0] += 0.5
    d4 = limiter.allow("client-a")
    assert d4.allowed is False
    assert d4.retry_after_seconds == pytest.approx(0.5)

    # Advance another 0.5s -> exactly 1 token refilled
    now[0] += 0.5
    d5 = limiter.allow("client-a")
    assert d5.allowed is True
    assert d5.remaining == pytest.approx(0.0)

    # Advance far ahead -> capped at burst_capacity (2), consuming 1 leaves 1
    now[0] += 60.0
    d6 = limiter.allow("client-a")
    assert d6.allowed is True
    assert d6.remaining == pytest.approx(1.0)


def test_rate_limiter_independent_buckets_per_client() -> None:
    now = [0.0]
    limiter = TokenBucketRateLimiter(
        requests_per_minute=60,
        burst_capacity=1,
        clock=lambda: now[0],
    )

    assert limiter.allow("ip-1").allowed is True
    assert limiter.allow("ip-1").allowed is False
    assert limiter.allow("ip-2").allowed is True
    assert limiter.allow("ip-2").allowed is False


def test_estimate_tokens_and_trim_disabled() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("a") == 1
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2

    msgs = [ChatMessage(role="user", content="hello     world")]
    res = trim_messages(msgs, TrimmerConfig(enabled=False))
    assert res.messages == msgs
    assert res.tokens_saved == 0
    assert res.dropped_messages == 0


def test_trim_messages_preserves_fenced_code_indentation() -> None:
    raw = (
        "Please   review    this   snippet:   \n\n\n\n"
        "```python\n"
        "def add(a, b):\n"
        "    x =   a + b\n"
        "\n"
        "    return x\n"
        "```\n\n\n"
        "Thanks   a    lot!   "
    )
    cfg = TrimmerConfig(collapse_whitespace=True, drop_empty_messages=True)
    res = trim_messages([ChatMessage(role="user", content=raw)], cfg)

    assert len(res.messages) == 1
    cleaned = res.messages[0].content
    assert "Please review this snippet:\n\n```python" in cleaned
    assert "    x =   a + b\n\n    return x\n```" in cleaned
    assert "Thanks a lot!" in cleaned
    assert "\n\n\n" not in cleaned
    assert res.trimmed_tokens < res.original_tokens
    assert res.tokens_saved == res.original_tokens - res.trimmed_tokens


def test_trim_messages_drops_empty_and_preserves_leading_system() -> None:
    msgs = [
        ChatMessage(role="system", content="You are concise."),
        ChatMessage(role="user", content="   \n\t  "),
        ChatMessage(role="user", content="turn 1"),
        ChatMessage(role="assistant", content="reply 1"),
        ChatMessage(role="user", content="turn 2"),
        ChatMessage(role="assistant", content="reply 2"),
        ChatMessage(role="user", content="turn 3"),
    ]
    cfg = TrimmerConfig(max_history_messages=4, drop_empty_messages=True)
    res = trim_messages(msgs, cfg)

    assert [m.role for m in res.messages] == ["system", "user", "assistant", "user"]
    assert res.messages[0].content == "You are concise."
    assert [m.content for m in res.messages[1:]] == ["turn 2", "reply 2", "turn 3"]
    # 1 empty message + 2 oldest conversation turns dropped
    assert res.dropped_messages == 3
    assert res.tokens_saved == res.original_tokens - res.trimmed_tokens
    assert res.tokens_saved > 0
