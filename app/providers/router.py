import asyncio
import secrets
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from app.providers.circuit_breaker import CircuitBreakerRegistry
from app.providers.exceptions import (
    AllDeploymentsFailedError,
    NoDeploymentsAvailableError,
    ProviderAuthError,
    ProviderNonRetryableError,
    ProviderRateLimitError,
    ProviderRetryableError,
    ProviderTimeoutError,
)
from app.providers.protocols import ProviderClient
from app.providers.schemas import (
    AttemptOutcome,
    CompletionRequest,
    CompletionResponse,
    ProviderAttempt,
    ProviderDeployment,
    ProviderExecutionResult,
)


def _default_random_unit() -> float:
    return secrets.randbelow(10_000) / 10_000


@dataclass(slots=True)
class _AttemptOutcome:
    response: CompletionResponse | None = None
    retry_deployment: bool = False
    retry_after_seconds: float | None = None


class ProviderRouter:
    """Executes completion requests with retries, timeouts, breakers, and failover."""

    def __init__(
        self,
        client: ProviderClient,
        deployments: Sequence[ProviderDeployment],
        *,
        circuit_breakers: CircuitBreakerRegistry | None = None,
        base_backoff_seconds: float = 0.2,
        max_backoff_seconds: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        random_unit: Callable[[], float] = _default_random_unit,
    ) -> None:
        if base_backoff_seconds <= 0:
            raise ValueError("base_backoff_seconds must be greater than zero.")
        if max_backoff_seconds < base_backoff_seconds:
            raise ValueError(
                "max_backoff_seconds must be at least base_backoff_seconds."
            )

        self._client = client
        self._circuit_breakers = circuit_breakers or CircuitBreakerRegistry(clock=clock)
        self._base_backoff_seconds = base_backoff_seconds
        self._max_backoff_seconds = max_backoff_seconds
        self._clock = clock
        self._sleep = sleep
        self._random_unit = random_unit

        grouped: dict[str, list[ProviderDeployment]] = {}
        for deployment in deployments:
            if not deployment.enabled:
                continue
            grouped.setdefault(deployment.model_id, []).append(deployment)

        self._deployments_by_model: dict[str, tuple[ProviderDeployment, ...]] = {
            model_id: tuple(sorted(items, key=lambda d: (d.priority, d.deployment_id)))
            for model_id, items in grouped.items()
        }

    async def execute(self, request: CompletionRequest) -> ProviderExecutionResult:
        """Route a request across enabled deployments for ``request.model_id``."""

        candidates = self._deployments_by_model.get(request.model_id)
        if not candidates:
            raise NoDeploymentsAvailableError(
                f"No enabled deployments found for model '{request.model_id}'."
            )

        deadline = (
            self._clock() + request.deadline_seconds
            if request.deadline_seconds is not None
            else None
        )
        attempts: list[ProviderAttempt] = []

        for deployment in candidates:
            response = await self._execute_deployment(
                deployment,
                request,
                deadline=deadline,
                attempts=attempts,
            )
            if response is not None:
                return ProviderExecutionResult(
                    response=response,
                    attempts=tuple(attempts),
                )

            if self._is_deadline_exhausted(deadline):
                break

        raise AllDeploymentsFailedError(
            f"All deployments failed for model '{request.model_id}'.",
            attempts=tuple(attempts),
        )

    async def _execute_deployment(
        self,
        deployment: ProviderDeployment,
        request: CompletionRequest,
        *,
        deadline: float | None,
        attempts: list[ProviderAttempt],
    ) -> CompletionResponse | None:
        max_attempts = 1 + deployment.max_retries

        for attempt_number in range(1, max_attempts + 1):
            remaining = self._remaining_deadline(deadline)
            if remaining is not None and remaining <= 0:
                attempts.append(
                    self._make_attempt(
                        deployment,
                        attempt_number,
                        AttemptOutcome.DEADLINE_EXCEEDED,
                        latency_ms=0,
                        error_type="DeadlineExceeded",
                    )
                )
                return None

            outcome = await self._run_single_attempt(
                deployment,
                request,
                attempt_number=attempt_number,
                remaining_deadline=remaining,
                attempts=attempts,
            )
            if outcome.response is not None:
                return outcome.response
            if not outcome.retry_deployment or attempt_number == max_attempts:
                return None

            delay = self._backoff_delay(
                attempt_number,
                retry_after_seconds=outcome.retry_after_seconds,
            )
            post_sleep_remaining = self._remaining_deadline(deadline)
            if post_sleep_remaining is not None and delay >= post_sleep_remaining:
                return None

            await self._sleep(delay)

        return None

    async def _run_single_attempt(
        self,
        deployment: ProviderDeployment,
        request: CompletionRequest,
        *,
        attempt_number: int,
        remaining_deadline: float | None,
        attempts: list[ProviderAttempt],
    ) -> _AttemptOutcome:
        allowed, is_probe = await self._circuit_breakers.acquire(
            deployment.deployment_id
        )
        if not allowed:
            attempts.append(
                self._make_attempt(
                    deployment,
                    attempt_number,
                    AttemptOutcome.CIRCUIT_OPEN,
                    latency_ms=0,
                    error_type="ProviderCircuitOpenError",
                )
            )
            return _AttemptOutcome(retry_deployment=False)

        timeout_seconds = (
            min(deployment.timeout_seconds, remaining_deadline)
            if remaining_deadline is not None
            else deployment.timeout_seconds
        )
        started_at = self._clock()

        try:
            async with asyncio.timeout(timeout_seconds):
                response = await self._client.complete(deployment, request)
        except (TimeoutError, ProviderTimeoutError) as exc:
            await self._circuit_breakers.record_failure(
                deployment.deployment_id,
                is_probe=is_probe,
            )
            attempts.append(
                self._make_attempt(
                    deployment,
                    attempt_number,
                    AttemptOutcome.TIMEOUT,
                    latency_ms=self._elapsed_ms(started_at),
                    error_type=type(exc).__name__,
                    outcome_unknown=True,
                )
            )
            return _AttemptOutcome(retry_deployment=True)
        except ProviderRateLimitError as exc:
            if is_probe:
                await self._circuit_breakers.release_probe(deployment.deployment_id)
            attempts.append(
                self._make_attempt(
                    deployment,
                    attempt_number,
                    AttemptOutcome.RATE_LIMITED,
                    latency_ms=self._elapsed_ms(started_at),
                    error_type=type(exc).__name__,
                )
            )
            return _AttemptOutcome(
                retry_deployment=True,
                retry_after_seconds=exc.retry_after_seconds,
            )
        except ProviderRetryableError as exc:
            await self._circuit_breakers.record_failure(
                deployment.deployment_id,
                is_probe=is_probe,
            )
            attempts.append(
                self._make_attempt(
                    deployment,
                    attempt_number,
                    AttemptOutcome.RETRYABLE_ERROR,
                    latency_ms=self._elapsed_ms(started_at),
                    error_type=type(exc).__name__,
                )
            )
            return _AttemptOutcome(
                retry_deployment=True,
                retry_after_seconds=exc.retry_after_seconds,
            )
        except ProviderAuthError as exc:
            await self._circuit_breakers.record_failure(
                deployment.deployment_id,
                is_probe=is_probe,
            )
            attempts.append(
                self._make_attempt(
                    deployment,
                    attempt_number,
                    AttemptOutcome.AUTH_ERROR,
                    latency_ms=self._elapsed_ms(started_at),
                    error_type=type(exc).__name__,
                )
            )
            return _AttemptOutcome(retry_deployment=False)
        except ProviderNonRetryableError as exc:
            if is_probe:
                await self._circuit_breakers.release_probe(deployment.deployment_id)
            attempts.append(
                self._make_attempt(
                    deployment,
                    attempt_number,
                    AttemptOutcome.NON_RETRYABLE_ERROR,
                    latency_ms=self._elapsed_ms(started_at),
                    error_type=type(exc).__name__,
                )
            )
            raise
        except BaseException:
            if is_probe:
                await self._circuit_breakers.release_probe(deployment.deployment_id)
            raise

        await self._circuit_breakers.record_success(
            deployment.deployment_id,
            is_probe=is_probe,
        )
        attempts.append(
            self._make_attempt(
                deployment,
                attempt_number,
                AttemptOutcome.SUCCESS,
                latency_ms=self._elapsed_ms(started_at),
            )
        )
        return _AttemptOutcome(response=response)

    def _backoff_delay(
        self,
        attempt_number: int,
        *,
        retry_after_seconds: float | None,
    ) -> float:
        exponent = max(0, attempt_number - 1)
        capped = min(
            self._max_backoff_seconds,
            self._base_backoff_seconds * (1 << exponent),
        )
        jittered = capped * self._random_unit()
        if retry_after_seconds is not None and retry_after_seconds > 0:
            return max(retry_after_seconds, jittered)
        return jittered

    def _remaining_deadline(self, deadline: float | None) -> float | None:
        if deadline is None:
            return None
        return deadline - self._clock()

    def _is_deadline_exhausted(self, deadline: float | None) -> bool:
        remaining = self._remaining_deadline(deadline)
        return remaining is not None and remaining <= 0

    def _elapsed_ms(self, started_at: float) -> int:
        return max(0, int((self._clock() - started_at) * 1000))

    @staticmethod
    def _make_attempt(
        deployment: ProviderDeployment,
        attempt_number: int,
        outcome: AttemptOutcome,
        *,
        latency_ms: int,
        error_type: str | None = None,
        outcome_unknown: bool = False,
    ) -> ProviderAttempt:
        return ProviderAttempt(
            deployment_id=deployment.deployment_id,
            provider=deployment.provider,
            attempt_number=attempt_number,
            outcome=outcome,
            latency_ms=latency_ms,
            error_type=error_type,
            outcome_unknown=outcome_unknown,
        )
