"""Thread-safe per-provider CLOSED -> OPEN -> HALF_OPEN circuit breaker."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from promptgate.models import CircuitState


class CircuitBreaker:
    """Protects upstream LLM providers with consecutive-failure tripping and cooldown probing."""

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_timeout_seconds: float = 30.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1.")
        if recovery_timeout_seconds <= 0:
            raise ValueError("recovery_timeout_seconds must be positive.")

        self._failure_threshold = failure_threshold
        self._recovery_timeout = float(recovery_timeout_seconds)
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()

        self._state: CircuitState = "CLOSED"
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._total_calls = 0
        self._total_failures = 0

    @property
    def state(self) -> CircuitState:
        with self._lock:
            return self._state

    @property
    def consecutive_failures(self) -> int:
        with self._lock:
            return self._consecutive_failures

    @property
    def opened_at(self) -> float | None:
        with self._lock:
            return self._opened_at

    @property
    def total_calls(self) -> int:
        with self._lock:
            return self._total_calls

    @property
    def total_failures(self) -> int:
        with self._lock:
            return self._total_failures

    def can_execute(self) -> bool:
        """Allow calls when CLOSED/HALF_OPEN, or transition OPEN -> HALF_OPEN after cooldown."""
        with self._lock:
            if self._state == "CLOSED":
                return True
            if self._state == "OPEN":
                if (
                    self._opened_at is not None
                    and self._clock() - self._opened_at >= self._recovery_timeout
                ):
                    self._state = "HALF_OPEN"
                    return True
                return False
            return True

    def record_success(self) -> None:
        """Reset failure counters and close the circuit."""
        with self._lock:
            self._total_calls += 1
            self._consecutive_failures = 0
            self._opened_at = None
            self._state = "CLOSED"

    def record_failure(self) -> None:
        """Record a failure and trip to OPEN when threshold is reached or HALF_OPEN probe fails."""
        with self._lock:
            self._total_calls += 1
            self._total_failures += 1
            self._consecutive_failures += 1
            if self._state == "HALF_OPEN" or self._consecutive_failures >= self._failure_threshold:
                self._state = "OPEN"
                self._opened_at = self._clock()
