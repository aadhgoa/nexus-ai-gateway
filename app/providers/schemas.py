from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _validate_identifier(value: str, field_name: str) -> str:
    if not value or not value.strip():
        raise ValueError(f"{field_name} must not be empty.")
    if value != value.strip():
        raise ValueError(
            f"{field_name} must not contain leading or trailing whitespace."
        )
    return value


class ChatMessage(BaseModel):
    """Provider-independent chat message."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Literal["system", "user", "assistant", "tool"]
    content: str


class TokenUsage(BaseModel):
    """Normalized token accounting returned by a provider call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_total_covers_parts(self) -> "TokenUsage":
        if self.total_tokens < self.prompt_tokens + self.completion_tokens:
            raise ValueError(
                "total_tokens must be at least prompt_tokens + completion_tokens."
            )
        return self


class CompletionRequest(BaseModel):
    """Normalized completion request routed across deployments."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    messages: tuple[ChatMessage, ...] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0, allow_inf_nan=False)
    max_tokens: int | None = Field(default=None, gt=0)
    deadline_seconds: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)

    @field_validator("model_id")
    @classmethod
    def validate_model_id(cls, value: str) -> str:
        return _validate_identifier(value, "model_id")


class CompletionResponse(BaseModel):
    """Normalized completion response returned by a provider adapter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    provider: str
    deployment_id: str
    content: str
    usage: TokenUsage
    finish_reason: str | None = None

    @field_validator("model_id", "provider", "deployment_id")
    @classmethod
    def validate_identifiers(cls, value: str) -> str:
        return _validate_identifier(value, "identifier")


class ProviderDeployment(BaseModel):
    """Concrete provider deployment backing a logical model ID."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    deployment_id: str
    model_id: str
    provider: str
    litellm_model: str
    priority: int = Field(default=100, ge=0)
    timeout_seconds: float = Field(default=30.0, gt=0.0, allow_inf_nan=False)
    max_retries: int = Field(default=2, ge=0, le=5)
    enabled: bool = True

    @field_validator("deployment_id", "model_id", "provider", "litellm_model")
    @classmethod
    def validate_identifiers(cls, value: str) -> str:
        return _validate_identifier(value, "identifier")


class AttemptOutcome(StrEnum):
    """Normalized outcome recorded for each deployment attempt."""

    SUCCESS = "success"
    RETRYABLE_ERROR = "retryable_error"
    RATE_LIMITED = "rate_limited"
    TIMEOUT = "timeout"
    AUTH_ERROR = "auth_error"
    NON_RETRYABLE_ERROR = "non_retryable_error"
    CIRCUIT_OPEN = "circuit_open"
    DEADLINE_EXCEEDED = "deadline_exceeded"


class ProviderAttempt(BaseModel):
    """Safe observability record for a single deployment execution attempt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    deployment_id: str
    provider: str
    attempt_number: int = Field(ge=1)
    outcome: AttemptOutcome
    latency_ms: int = Field(ge=0)
    error_type: str | None = None
    outcome_unknown: bool = False

    @field_validator("deployment_id", "provider")
    @classmethod
    def validate_identifiers(cls, value: str) -> str:
        return _validate_identifier(value, "identifier")


class ProviderExecutionResult(BaseModel):
    """Final completion response paired with its execution attempt trail."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    response: CompletionResponse
    attempts: tuple[ProviderAttempt, ...] = Field(min_length=1)
