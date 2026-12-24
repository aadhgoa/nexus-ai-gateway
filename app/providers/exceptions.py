from app.providers.schemas import ProviderAttempt


class ProviderError(Exception):
    """Base error for provider execution failures."""

    outcome_unknown: bool = False

    def __init__(
        self,
        message: str,
        *,
        deployment_id: str | None = None,
        provider: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.deployment_id = deployment_id
        self.provider = provider
        self.status_code = status_code


class ProviderRetryableError(ProviderError):
    """Transient provider failure eligible for retry and failover."""

    def __init__(
        self,
        message: str,
        *,
        deployment_id: str | None = None,
        provider: str | None = None,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(
            message,
            deployment_id=deployment_id,
            provider=provider,
            status_code=status_code,
        )
        self.retry_after_seconds = retry_after_seconds


class ProviderRateLimitError(ProviderRetryableError):
    """Upstream HTTP 429; request was explicitly rejected before execution."""


class ProviderTimeoutError(ProviderRetryableError):
    """Request timed out; provider execution and billing outcome are unknown."""

    outcome_unknown: bool = True


class ProviderAuthError(ProviderError):
    """Upstream auth failure; do not retry same deployment, may fail over."""


class ProviderNonRetryableError(ProviderError):
    """Permanent request error; neither retry nor fail over."""


class ProviderCircuitOpenError(ProviderError):
    """Raised when a deployment is skipped because its circuit is open."""


class NoDeploymentsAvailableError(ProviderError):
    """Raised when no enabled deployments exist for the requested model."""


class AllDeploymentsFailedError(ProviderError):
    """Raised when every candidate deployment fails to complete a request."""

    def __init__(
        self,
        message: str,
        *,
        attempts: tuple[ProviderAttempt, ...],
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.outcome_unknown = any(attempt.outcome_unknown for attempt in attempts)
