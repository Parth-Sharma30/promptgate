"""Complexity-based provider routing with circuit breakers and automatic failover."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Literal

from promptgate.models import (
    ChatCompletionRequest,
    ChatMessage,
    GatewayConfig,
    ProviderStatus,
    RouteResult,
)
from promptgate.routing.circuit import CircuitBreaker
from promptgate.routing.providers import ProviderError, UpstreamProvider

Complexity = Literal["simple", "complex"]

_COMPLEX_KEYWORD_RE = re.compile(
    r"\b(architect|prove|optimize|refactor|compare|design)\b",
    re.IGNORECASE,
)


def classify_complexity(
    messages: list[ChatMessage],
    simple_max_chars: int = 280,
) -> Complexity:
    """Classify prompt complexity from length, fenced code blocks, and reasoning keywords."""
    combined = "\n".join(msg.content for msg in messages)
    if len(combined) > simple_max_chars:
        return "complex"
    if "```" in combined:
        return "complex"
    if _COMPLEX_KEYWORD_RE.search(combined):
        return "complex"
    return "simple"


class ComplexityRouter:
    """Routes requests across configured providers using complexity scoring and circuit breakers."""

    def __init__(
        self,
        cfg: GatewayConfig,
        providers: dict[str, UpstreamProvider],
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.cfg = cfg
        self.providers = providers
        self._clock = clock
        self._breakers: dict[str, CircuitBreaker] = {
            name: CircuitBreaker(
                failure_threshold=cfg.circuit_breaker.failure_threshold,
                recovery_timeout_seconds=cfg.circuit_breaker.recovery_timeout_seconds,
                clock=clock,
            )
            for name in providers
        }

    def _ordered_provider_names(self) -> list[str]:
        names: list[str] = []
        for name in self.cfg.routing.failover_order:
            if name in self.providers and name not in names:
                names.append(name)
        for name in self.providers:
            if name not in names:
                names.append(name)
        return names

    def select_chain(
        self,
        complexity: Complexity,
        requested_provider: str | None = None,
    ) -> list[str]:
        """Return ordered configured provider names for the given prompt complexity."""
        ordered = self._ordered_provider_names()
        configured = [name for name in ordered if self.providers[name].is_configured()]

        if complexity == "simple":
            chain = sorted(
                configured,
                key=lambda name: (0 if name == "ollama" else 1, ordered.index(name)),
            )
        else:
            chain = sorted(
                configured,
                key=lambda name: (1 if name == "ollama" else 0, ordered.index(name)),
            )

        if requested_provider:
            req = requested_provider.strip().lower()
            if req in chain:
                chain.remove(req)
                chain.insert(0, req)

        return chain

    async def route(
        self,
        request: ChatCompletionRequest,
        requested_provider: str | None = None,
    ) -> RouteResult:
        """Route request to the first healthy provider in the chain with automatic failover."""
        complexity = classify_complexity(
            request.messages,
            simple_max_chars=self.cfg.routing.simple_prompt_max_chars,
        )
        chain = self.select_chain(complexity, requested_provider=requested_provider)
        errors: list[str] = []
        attempts = 0

        for provider_name in chain:
            breaker = self._breakers[provider_name]
            if not breaker.can_execute():
                errors.append(f"{provider_name}: circuit OPEN")
                continue

            provider = self.providers[provider_name]
            prov_cfg = self.cfg.routing.providers.get(provider_name)
            model = (
                request.model
                if request.model and request.model.lower() != "auto"
                else (prov_cfg.default_model if prov_cfg else None)
            )

            attempts += 1
            try:
                response = await provider.complete(request, model=model)
            except ProviderError as exc:
                breaker.record_failure()
                errors.append(f"{provider_name}: {exc}")
                continue
            # Intentional broad catch: unexpected provider errors still trip breaker and failover.
            except Exception as exc:  # noqa: BLE001
                breaker.record_failure()
                errors.append(f"{provider_name}: {exc}")
                continue

            breaker.record_success()
            return RouteResult(
                response=response,
                provider=provider_name,
                model=response.model,
                complexity=complexity,
                failover_attempts=attempts - 1,
            )

        detail = "; ".join(errors) if errors else "no configured providers available"
        raise ProviderError(
            f"All upstream providers failed or circuits OPEN ({detail}).",
            provider="router",
        )

    def get_statuses(self) -> list[ProviderStatus]:
        """Return live circuit breaker and availability status for all known providers."""
        statuses: list[ProviderStatus] = []
        for name in self._ordered_provider_names():
            provider = self.providers[name]
            breaker = self._breakers[name]
            statuses.append(
                ProviderStatus(
                    name=name,
                    state=breaker.state,
                    consecutive_failures=breaker.consecutive_failures,
                    total_calls=breaker.total_calls,
                    total_failures=breaker.total_failures,
                    available=provider.is_configured() and breaker.state != "OPEN",
                )
            )
        return statuses
