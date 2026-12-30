"""Thread-safe per-client token-bucket rate limiter."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from promptgate.models import RateLimitDecision


class TokenBucketRateLimiter:
    """Per-client-key token bucket supporting an injectable clock for deterministic tests."""

    def __init__(
        self,
        requests_per_minute: float,
        burst_capacity: int,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be positive.")
        if burst_capacity < 1:
            raise ValueError("burst_capacity must be at least 1.")

        self._rate_per_second = float(requests_per_minute) / 60.0
        self._capacity = float(burst_capacity)
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}

    def allow(self, client_key: str) -> RateLimitDecision:
        """Refill client_key's bucket, consume 1 token if available, and return the decision."""
        with self._lock:
            now = self._clock()
            state = self._buckets.get(client_key)
            if state is None:
                tokens = self._capacity
            else:
                prev_tokens, last_refill = state
                elapsed = max(0.0, now - last_refill)
                tokens = min(self._capacity, prev_tokens + elapsed * self._rate_per_second)

            if tokens >= 1.0:
                tokens -= 1.0
                self._buckets[client_key] = (tokens, now)
                return RateLimitDecision(
                    allowed=True,
                    remaining=tokens,
                    retry_after_seconds=0.0,
                )

            self._buckets[client_key] = (tokens, now)
            retry_after = (1.0 - tokens) / self._rate_per_second
            return RateLimitDecision(
                allowed=False,
                remaining=tokens,
                retry_after_seconds=retry_after,
            )
