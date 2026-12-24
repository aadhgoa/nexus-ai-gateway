from pydantic import BaseModel, ConfigDict, Field

from app.providers.schemas import ChatMessage, TokenUsage
from app.routing.schemas import ModelCapability, ModelTier, RoutingMode


class ChatCompletionRequest(BaseModel):
    """Public request payload for ``POST /v1/chat/completions``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    messages: tuple[ChatMessage, ...] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0, allow_inf_nan=False)
    max_tokens: int | None = Field(default=None, gt=0)
    deadline_seconds: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    required_capabilities: frozenset[ModelCapability] = Field(
        default_factory=lambda: frozenset({ModelCapability.TEXT}),
        min_length=1,
    )
    min_tier: ModelTier = ModelTier.SMALL


class GatewayRoutingMetadata(BaseModel):
    """Safe routing and execution metadata returned alongside completions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    selected_model_id: str
    provider: str
    deployment_id: str
    tier: ModelTier
    routing_mode: RoutingMode
    routing_reason: str
    attempt_count: int = Field(ge=1)


class ChatCompletionResponse(BaseModel):
    """Normalized completion response returned by ``POST /v1/chat/completions``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    content: str
    finish_reason: str | None = None
    usage: TokenUsage
    routing: GatewayRoutingMetadata
    cost_micro_usd: int | None = Field(default=None, ge=0)
