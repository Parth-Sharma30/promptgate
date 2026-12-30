"""Pydantic v2 models for PromptGate configuration, OpenAI-compatible API, and core stages."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RateLimitConfig(BaseModel):
    enabled: bool = True
    requests_per_minute: float = Field(default=60.0, gt=0.0)
    burst_capacity: int = Field(default=10, ge=1)


class TrimmerConfig(BaseModel):
    enabled: bool = True
    max_history_messages: int = Field(default=12, ge=1)
    collapse_whitespace: bool = True
    drop_empty_messages: bool = True


class CacheConfig(BaseModel):
    enabled: bool = True
    exact_max_entries: int = Field(default=1000, ge=1)
    ttl_seconds: int = Field(default=3600, ge=1)
    semantic_enabled: bool = True
    semantic_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    embedder: str = "local_tfidf"


class CircuitBreakerConfig(BaseModel):
    failure_threshold: int = Field(default=3, ge=1)
    recovery_timeout_seconds: float = Field(default=30.0, gt=0.0)


class ProviderConfig(BaseModel):
    default_model: str = Field(..., min_length=1)
    input_cost_per_1m_usd: float = Field(default=0.0, ge=0.0)
    output_cost_per_1m_usd: float = Field(default=0.0, ge=0.0)


class RoutingConfig(BaseModel):
    failover_order: list[str] = Field(default_factory=list)
    simple_prompt_max_chars: int = Field(default=280, ge=1)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)


class GatewayConfig(BaseModel):
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)
    trimmer: TrimmerConfig = Field(default_factory=TrimmerConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    circuit_breaker: CircuitBreakerConfig = Field(default_factory=CircuitBreakerConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)


class ChatMessage(BaseModel):
    role: str = Field(..., min_length=1)
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "auto"
    messages: list[ChatMessage]
    temperature: float = 0.7
    max_tokens: int | None = None
    stream: bool = False
    extra_cache_bypass: bool = False


class UsageStats(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatChoice]
    usage: UsageStats


class TrimResult(BaseModel):
    messages: list[ChatMessage]
    original_tokens: int
    trimmed_tokens: int
    tokens_saved: int
    dropped_messages: int


class RateLimitDecision(BaseModel):
    allowed: bool
    remaining: float
    retry_after_seconds: float


class CacheHit(BaseModel):
    hit_type: Literal["EXACT_HIT", "SEMANTIC_HIT"]
    similarity: float
    response: ChatCompletionResponse
    cache_key: str
    hit_count: int = 1


class CacheEntrySummary(BaseModel):
    cache_key: str
    prompt_preview: str
    model: str
    hit_count: int
    created_at: str
    expires_at: str


CircuitState = Literal["CLOSED", "OPEN", "HALF_OPEN"]


class ProviderStatus(BaseModel):
    name: str
    state: CircuitState
    consecutive_failures: int
    total_calls: int
    total_failures: int
    available: bool


class RouteResult(BaseModel):
    response: ChatCompletionResponse
    provider: str
    model: str
    complexity: Literal["simple", "complex"]
    failover_attempts: int


CacheStatus = Literal["EXACT_HIT", "SEMANTIC_HIT", "MISS", "RATE_LIMITED", "ERROR"]


class TraceRecord(BaseModel):
    id: int | None = None
    request_id: str
    created_at: str
    prompt_preview: str
    cache_status: CacheStatus
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    tokens_saved: int
    estimated_cost_usd: float
    cost_saved_usd: float
    latency_ms: float
    status_code: int


class LatencyStats(BaseModel):
    p50_ms: float
    p95_ms: float
    p99_ms: float
    avg_ms: float


class MetricsSummary(BaseModel):
    total_requests: int
    exact_hits: int
    semantic_hits: int
    misses: int
    rate_limited: int
    errors: int
    cache_hit_rate_pct: float
    total_tokens_used: int
    total_tokens_saved: int
    total_cost_usd: float
    total_cost_saved_usd: float
    overall_latency: LatencyStats
    cache_hit_latency: LatencyStats
    upstream_latency: LatencyStats
