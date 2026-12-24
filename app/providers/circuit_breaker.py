import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum


class CircuitState(StrEnum):
    """Health state tracked per concrete provider deployment."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(slots=True)
class _BreakerEntry:
    state: CircuitState = CircuitState.CLOSED
    consecutive_failures: int = 0
    consecutive_successes: int = 0
    open_until: float = 0.0
    probe_in_flight: bool = False


class CircuitBreakerRegistry:
    """Thread/task-safe per-deployment circuit breakers.

    The internal lock only protects state transitions and is never held across
    provider network calls.
    """

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        recovery_cooldown_seconds: float = 30.0,
        success_threshold: int = 2,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold <= 0:
            raise ValueError("Failure threshold must be greater than zero.")
        if recovery_cooldown_seconds <= 0:
            raise ValueError("Recovery cooldown must be greater than zero.")
        if success_threshold <= 0:
            raise ValueError("Success threshold must be greater than zero.")

        self._failure_threshold = failure_threshold
        self._recovery_cooldown_seconds = recovery_cooldown_seconds
        self._success_threshold = success_threshold
        self._clock = clock
        self._lock = asyncio.Lock()
        self._entries: dict[str, _BreakerEntry] = {}

    def state(self, deployment_id: str) -> CircuitState:
        """Return the current recorded state for a deployment."""
        entry = self._entries.get(deployment_id)
        return CircuitState.CLOSED if entry is None else entry.state

    async def acquire(self, deployment_id: str) -> tuple[bool, bool]:
        """Return ``(allowed, is_probe)`` for a call to ``deployment_id``."""

        async with self._lock:
            entry = self._entries.setdefault(deployment_id, _BreakerEntry())

            if entry.state is CircuitState.CLOSED:
                return True, False

            if entry.state is CircuitState.OPEN:
                if self._clock() < entry.open_until:
                    return False, False
                entry.state = CircuitState.HALF_OPEN
                entry.consecutive_successes = 0
                entry.probe_in_flight = True
                return True, True

            if entry.probe_in_flight:
                return False, False

            entry.probe_in_flight = True
            return True, True

    async def record_success(self, deployment_id: str, *, is_probe: bool) -> None:
        """Record a successful call for ``deployment_id``."""

        async with self._lock:
            entry = self._entries.setdefault(deployment_id, _BreakerEntry())
            entry.consecutive_failures = 0

            if not is_probe:
                return

            entry.probe_in_flight = False
            entry.consecutive_successes += 1

            if entry.consecutive_successes >= self._success_threshold:
                entry.state = CircuitState.CLOSED
                entry.consecutive_successes = 0

    async def record_failure(self, deployment_id: str, *, is_probe: bool) -> None:
        """Record a health failure (5xx, timeout, auth) for ``deployment_id``."""

        async with self._lock:
            entry = self._entries.setdefault(deployment_id, _BreakerEntry())

            if is_probe:
                entry.probe_in_flight = False
                entry.consecutive_successes = 0
                self._open_entry(entry)
                return

            if entry.state is not CircuitState.CLOSED:
                return

            entry.consecutive_failures += 1
            if entry.consecutive_failures >= self._failure_threshold:
                self._open_entry(entry)

    async def release_probe(self, deployment_id: str) -> None:
        """Release a half-open probe slot without changing health counters."""

        async with self._lock:
            entry = self._entries.get(deployment_id)
            if entry is not None:
                entry.probe_in_flight = False

    def _open_entry(self, entry: _BreakerEntry) -> None:
        entry.state = CircuitState.OPEN
        entry.consecutive_failures = 0
        entry.open_until = self._clock() + self._recovery_cooldown_seconds
