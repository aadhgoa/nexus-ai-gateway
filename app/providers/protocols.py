from typing import Protocol

from app.providers.schemas import (
    CompletionRequest,
    CompletionResponse,
    ProviderDeployment,
)


class ProviderClient(Protocol):
    """Contract implemented by provider adapters (e.g., LiteLLM)."""

    async def complete(
        self,
        deployment: ProviderDeployment,
        request: CompletionRequest,
    ) -> CompletionResponse:
        """Execute a single completion request against a concrete deployment."""
        ...
