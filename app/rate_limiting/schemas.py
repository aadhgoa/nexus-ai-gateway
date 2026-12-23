from pydantic import BaseModel, ConfigDict, Field


class RateLimitDecision(BaseModel):
    """Represents the outcome of a rate-limit evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    allowed: bool
    limit: int = Field(gt=0)
    remaining: int = Field(ge=0)
    retry_after: int | None = Field(default=None, ge=0)
