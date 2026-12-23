from decimal import Decimal
from enum import IntEnum, StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

AUTO_MODEL_ID = "auto"


def _validate_identifier(value: str, field_name: str) -> str:
    if not value or not value.strip():
        raise ValueError(f"{field_name} must not be empty.")
    if value != value.strip():
        raise ValueError(
            f"{field_name} must not contain leading or trailing whitespace."
        )
    return value


class ModelTier(IntEnum):
    """Relative capability and cost tier for registered models."""

    SMALL = 1
    MEDIUM = 2
    LARGE = 3


class ModelCapability(StrEnum):
    """Functional capabilities a model may support."""

    TEXT = "text"
    VISION = "vision"
    TOOL_CALLING = "tool_calling"
    STRUCTURED_OUTPUT = "structured_output"
    REASONING = "reasoning"


class RoutingStrategy(StrEnum):
    """Optimization preference when ranking eligible models."""

    COST_OPTIMIZED = "cost_optimized"
    BALANCED = "balanced"
    QUALITY_FIRST = "quality_first"


class RoutingMode(StrEnum):
    """Whether the model was requested explicitly or chosen automatically."""

    EXPLICIT = "explicit"
    AUTO = "auto"


class ModelProfile(BaseModel):
    """Static metadata describing a routable model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    provider: str
    tier: ModelTier
    capabilities: frozenset[ModelCapability] = Field(min_length=1)
    cost_per_1m_tokens: Decimal = Field(ge=0, allow_inf_nan=False)
    latency_ms: int = Field(gt=0)

    @field_validator("model_id")
    @classmethod
    def validate_model_id(cls, value: str) -> str:
        validated = _validate_identifier(value, "model_id")
        if validated == AUTO_MODEL_ID:
            raise ValueError(f"model_id '{AUTO_MODEL_ID}' is reserved.")
        return validated

    @field_validator("provider")
    @classmethod
    def validate_provider(cls, value: str) -> str:
        return _validate_identifier(value, "provider")


class ApiKeyRoutingPolicy(BaseModel):
    """Per-API-key model permissions and intelligent-routing configuration.

    An empty ``allowed_models`` set always means no models are permitted
    (fail-closed).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = False
    allowed_models: frozenset[str] = Field(default_factory=frozenset)
    max_tier: ModelTier = ModelTier.LARGE
    strategy: RoutingStrategy = RoutingStrategy.BALANCED

    @field_validator("allowed_models")
    @classmethod
    def validate_allowed_models(cls, values: frozenset[str]) -> frozenset[str]:
        for model_id in values:
            validated = _validate_identifier(model_id, "allowed_models entry")
            if validated == AUTO_MODEL_ID:
                raise ValueError(
                    f"allowed_models must not contain reserved id '{AUTO_MODEL_ID}'."
                )
        return values

    @model_validator(mode="after")
    def validate_enabled_requires_allowlist(self) -> "ApiKeyRoutingPolicy":
        if self.enabled and not self.allowed_models:
            raise ValueError(
                "allowed_models must not be empty when routing is enabled."
            )
        return self


class RoutingRequest(BaseModel):
    """Normalized request inputs evaluated by the model router."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    required_capabilities: frozenset[ModelCapability] = Field(
        default_factory=lambda: frozenset({ModelCapability.TEXT}),
        min_length=1,
    )
    min_tier: ModelTier = ModelTier.SMALL

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        return _validate_identifier(value, "model")


class RoutingDecision(BaseModel):
    """Auditable outcome produced by the model router."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    selected_model_id: str
    provider: str
    tier: ModelTier
    mode: RoutingMode
    reason: str

    @field_validator("selected_model_id")
    @classmethod
    def validate_selected_model_id(cls, value: str) -> str:
        validated = _validate_identifier(value, "selected_model_id")
        if validated == AUTO_MODEL_ID:
            raise ValueError(f"selected_model_id must not be '{AUTO_MODEL_ID}'.")
        return validated

    @field_validator("provider")
    @classmethod
    def validate_provider(cls, value: str) -> str:
        return _validate_identifier(value, "provider")

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str) -> str:
        return _validate_identifier(value, "reason")
