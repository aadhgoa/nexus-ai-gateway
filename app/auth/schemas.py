import uuid

from pydantic import BaseModel, ConfigDict, Field

from app.routing.schemas import ApiKeyRoutingPolicy


class AuthenticatedApiKey(BaseModel):
    """Immutable authenticated caller context passed through the gateway.

    Exposes the internal ``api_key_id`` and safe display ``key_prefix`` only —
    never the raw API secret or its digest.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    api_key_id: uuid.UUID
    organization_id: uuid.UUID
    key_prefix: str = Field(min_length=1)
    rate_limit_requests: int = Field(gt=0)
    rate_limit_window_seconds: int = Field(gt=0)
    routing_policy: ApiKeyRoutingPolicy
