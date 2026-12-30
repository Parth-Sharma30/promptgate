"""OpenAI-compatible FastAPI gateway server wiring all 6 PromptGate stages."""

from __future__ import annotations

import hashlib
import math
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from promptgate import __version__
from promptgate.cache import ExactLRUCache, SemanticCache, TwoTierCache, create_embedder
from promptgate.config import load_config
from promptgate.models import (
    ChatCompletionRequest,
    ChatMessage,
    GatewayConfig,
    ProviderConfig,
    TraceRecord,
)
from promptgate.ratelimit import TokenBucketRateLimiter
from promptgate.routing import ComplexityRouter, ProviderError, build_default_providers
from promptgate.routing.providers import UpstreamProvider
from promptgate.telemetry import TelemetryStore, estimate_cost_usd
from promptgate.trimmer import trim_messages

STATIC_INDEX = Path(__file__).resolve().parent / "web" / "static" / "index.html"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _extract_client_key(request: Request) -> str:
    auth = request.headers.get("authorization", "").strip()
    if auth:
        digest = hashlib.sha256(auth.encode("utf-8")).hexdigest()[:16]
        return f"auth:{digest}"
    if request.client and request.client.host:
        return f"ip:{request.client.host}"
    return "ip:unknown"


def _prompt_preview(messages: list[ChatMessage], limit: int = 100) -> str:
    user_parts = [m.content for m in messages if m.role.strip().lower() == "user"]
    raw = " ".join(user_parts if user_parts else [m.content for m in messages])
    collapsed = " ".join(raw.split())
    return collapsed if len(collapsed) <= limit else f"{collapsed[: limit - 3]}..."


def _find_provider_cfg_for_model(cfg: GatewayConfig, model: str) -> ProviderConfig | None:
    for prov_cfg in cfg.routing.providers.values():
        if prov_cfg.default_model == model:
            return prov_cfg
    return None


def _fallback_status_html() -> str:
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'>"
        "<title>PromptGate Gateway</title></head>"
        "<body style='font-family:Inter,system-ui,sans-serif;padding:2rem;color:#111110;'>"
        f"<h1>PromptGate v{__version__}</h1>"
        "<p>OpenAI-compatible AI Semantic Cache, Token Optimizer &amp; Failover Gateway.</p>"
        "<ul>"
        "<li><a href='/api/health'>/api/health</a></li>"
        "<li><a href='/docs'>/docs</a> (OpenAPI interactive docs)</li>"
        "</ul>"
        "</body></html>"
    )


def create_app(
    cfg: GatewayConfig | None = None,
    db_path: Path | str | None = None,
    providers: dict[str, UpstreamProvider] | None = None,
    clock: Callable[[], float] | None = None,
) -> FastAPI:
    """Create and configure the PromptGate FastAPI gateway application."""
    gateway_cfg = cfg if cfg is not None else load_config()
    resolved_db = Path(
        db_path
        if db_path is not None
        else (os.environ.get("PROMPTGATE_DB_PATH") or "promptgate.db")
    ).expanduser().resolve()

    limiter = TokenBucketRateLimiter(
        requests_per_minute=gateway_cfg.rate_limit.requests_per_minute,
        burst_capacity=gateway_cfg.rate_limit.burst_capacity,
        clock=clock,
    )
    exact_cache = ExactLRUCache(
        max_entries=gateway_cfg.cache.exact_max_entries,
        ttl_seconds=gateway_cfg.cache.ttl_seconds,
        clock=clock,
    )
    semantic_cache: SemanticCache | None = None
    if gateway_cfg.cache.semantic_enabled:
        embedder = create_embedder(gateway_cfg.cache.embedder)
        semantic_cache = SemanticCache(
            db_path=resolved_db,
            embedder=embedder,
            threshold=gateway_cfg.cache.semantic_threshold,
            ttl_seconds=gateway_cfg.cache.ttl_seconds,
            clock=clock,
        )
    cache = TwoTierCache(exact_cache=exact_cache, semantic_cache=semantic_cache)

    upstream_providers = (
        providers if providers is not None else build_default_providers(gateway_cfg)
    )
    router = ComplexityRouter(gateway_cfg, upstream_providers, clock=clock)
    telemetry = TelemetryStore(db_path=resolved_db)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            telemetry.close()
            if semantic_cache is not None:
                semantic_cache.close()

    api = FastAPI(
        title="PromptGate",
        version=__version__,
        description=(
            "Local-first OpenAI-compatible AI Semantic Cache, "
            "Token Optimizer & Failover Gateway."
        ),
        lifespan=lifespan,
    )

    @api.get("/", response_model=None)
    def serve_root() -> FileResponse | HTMLResponse:
        if STATIC_INDEX.is_file():
            return FileResponse(STATIC_INDEX, media_type="text/html")
        return HTMLResponse(content=_fallback_status_html(), status_code=200)

    @api.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        body: ChatCompletionRequest,
        request: Request,
    ) -> JSONResponse:
        started = time.perf_counter()
        request_id = f"pg-{uuid.uuid4().hex[:12]}"
        preview = _prompt_preview(body.messages)

        # Stage 1: Per-client Token-Bucket Rate Limiter
        if gateway_cfg.rate_limit.enabled:
            client_key = _extract_client_key(request)
            decision = limiter.allow(client_key)
            if not decision.allowed:
                latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                retry_after = str(max(1, math.ceil(decision.retry_after_seconds)))
                telemetry.record(
                    TraceRecord(
                        request_id=request_id,
                        created_at=_utc_now_iso(),
                        prompt_preview=preview,
                        cache_status="RATE_LIMITED",
                        provider="gateway",
                        model=body.model,
                        prompt_tokens=0,
                        completion_tokens=0,
                        tokens_saved=0,
                        estimated_cost_usd=0.0,
                        cost_saved_usd=0.0,
                        latency_ms=latency_ms,
                        status_code=429,
                    )
                )
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": {
                            "message": "Rate limit exceeded. Please retry shortly.",
                            "type": "rate_limit_error",
                            "retry_after_seconds": round(decision.retry_after_seconds, 3),
                        }
                    },
                    headers={
                        "Retry-After": retry_after,
                        "X-PromptGate-Cache": "RATE_LIMITED",
                        "X-PromptGate-Latency-Ms": f"{latency_ms:.2f}",
                    },
                )

        # Stage 2: Code-aware Prompt Trimmer
        trim_res = trim_messages(body.messages, gateway_cfg.trimmer)
        trimmed_request = body.model_copy(update={"messages": trim_res.messages})

        # Stage 3: 2-Tier Exact LRU + Semantic Vector Cache
        if gateway_cfg.cache.enabled and not body.extra_cache_bypass:
            hit = cache.lookup(
                trimmed_request.messages,
                model=trimmed_request.model,
                temperature=trimmed_request.temperature,
            )
            if hit is not None:
                latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                cached_usage = hit.response.usage
                tokens_saved = cached_usage.total_tokens + trim_res.tokens_saved
                prov_cfg = _find_provider_cfg_for_model(gateway_cfg, hit.response.model)
                cost_saved = estimate_cost_usd(
                    cached_usage.prompt_tokens + trim_res.tokens_saved,
                    cached_usage.completion_tokens,
                    prov_cfg,
                )
                telemetry.record(
                    TraceRecord(
                        request_id=request_id,
                        created_at=_utc_now_iso(),
                        prompt_preview=preview,
                        cache_status=hit.hit_type,
                        provider="cache",
                        model=hit.response.model,
                        prompt_tokens=0,
                        completion_tokens=0,
                        tokens_saved=tokens_saved,
                        estimated_cost_usd=0.0,
                        cost_saved_usd=cost_saved,
                        latency_ms=latency_ms,
                        status_code=200,
                    )
                )
                return JSONResponse(
                    status_code=200,
                    content=hit.response.model_dump(mode="json"),
                    headers={
                        "X-PromptGate-Cache": hit.hit_type,
                        "X-PromptGate-Provider": "cache",
                        "X-PromptGate-Similarity": f"{hit.similarity:.2f}",
                        "X-PromptGate-Tokens-Saved": str(tokens_saved),
                        "X-PromptGate-Latency-Ms": f"{latency_ms:.2f}",
                    },
                )

        # Stage 4: Complexity Router + Circuit Breaker + Failover
        requested_provider = request.headers.get("X-PromptGate-Provider")
        try:
            route_res = await router.route(
                trimmed_request,
                requested_provider=requested_provider,
            )
        except ProviderError as exc:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            telemetry.record(
                TraceRecord(
                    request_id=request_id,
                    created_at=_utc_now_iso(),
                    prompt_preview=preview,
                    cache_status="ERROR",
                    provider=exc.provider,
                    model=body.model,
                    prompt_tokens=0,
                    completion_tokens=0,
                    tokens_saved=0,
                    estimated_cost_usd=0.0,
                    cost_saved_usd=0.0,
                    latency_ms=latency_ms,
                    status_code=503,
                )
            )
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "message": str(exc),
                        "type": "upstream_unavailable",
                        "provider": exc.provider,
                    }
                },
                headers={
                    "X-PromptGate-Cache": "ERROR",
                    "X-PromptGate-Provider": exc.provider,
                    "X-PromptGate-Latency-Ms": f"{latency_ms:.2f}",
                },
            )

        if gateway_cfg.cache.enabled:
            cache.store(
                trimmed_request.messages,
                model=trimmed_request.model,
                temperature=trimmed_request.temperature,
                response=route_res.response,
            )

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        usage = route_res.response.usage
        prov_cfg = gateway_cfg.routing.providers.get(route_res.provider)
        estimated_cost = estimate_cost_usd(
            usage.prompt_tokens,
            usage.completion_tokens,
            prov_cfg,
        )
        cost_saved = estimate_cost_usd(trim_res.tokens_saved, 0, prov_cfg)

        # Stage 5: SQLite Telemetry Trace
        telemetry.record(
            TraceRecord(
                request_id=request_id,
                created_at=_utc_now_iso(),
                prompt_preview=preview,
                cache_status="MISS",
                provider=route_res.provider,
                model=route_res.model,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                tokens_saved=trim_res.tokens_saved,
                estimated_cost_usd=estimated_cost,
                cost_saved_usd=cost_saved,
                latency_ms=latency_ms,
                status_code=200,
            )
        )

        return JSONResponse(
            status_code=200,
            content=route_res.response.model_dump(mode="json"),
            headers={
                "X-PromptGate-Cache": "MISS",
                "X-PromptGate-Provider": route_res.provider,
                "X-PromptGate-Complexity": route_res.complexity,
                "X-PromptGate-Tokens-Saved": str(trim_res.tokens_saved),
                "X-PromptGate-Latency-Ms": f"{latency_ms:.2f}",
            },
        )

    @api.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "embedder": gateway_cfg.cache.embedder,
            "providers": [p.model_dump() for p in router.get_statuses()],
        }

    @api.get("/api/metrics")
    def metrics() -> dict[str, Any]:
        return telemetry.get_metrics().model_dump()

    @api.get("/api/traces")
    def list_traces(limit: int = Query(default=50, ge=1, le=200)) -> list[dict[str, Any]]:
        return [trace.model_dump() for trace in telemetry.list_traces(limit=limit)]

    @api.delete("/api/traces")
    def clear_traces() -> dict[str, int]:
        return {"deleted": telemetry.clear()}

    @api.get("/api/cache")
    def list_cache(limit: int = Query(default=50, ge=1, le=200)) -> list[dict[str, Any]]:
        if semantic_cache is None:
            return []
        return [entry.model_dump() for entry in semantic_cache.list_entries(limit=limit)]

    @api.delete("/api/cache")
    def purge_cache() -> dict[str, int]:
        return {"deleted": cache.purge()}

    return api
