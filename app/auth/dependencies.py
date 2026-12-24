from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status

from app.auth.exceptions import AuthenticationError
from app.auth.schemas import AuthenticatedApiKey
from app.auth.service import ApiKeyAuthService


def extract_bearer_token(authorization: str | None) -> str | None:
    """Extract a bearer token strictly from an ``Authorization`` header."""

    if not authorization:
        return None

    parts = authorization.split(" ")
    if len(parts) != 2:
        return None

    scheme, token = parts
    if scheme.lower() != "bearer" or not token:
        return None

    return token


def get_auth_service(request: Request) -> ApiKeyAuthService:
    """Resolve the configured ``ApiKeyAuthService`` from application state."""

    service = getattr(request.app.state, "auth_service", None)
    if not isinstance(service, ApiKeyAuthService):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service is not configured.",
        )
    return service


async def require_api_key(
    auth_service: Annotated[ApiKeyAuthService, Depends(get_auth_service)],
    authorization: Annotated[str | None, Header()] = None,
) -> AuthenticatedApiKey:
    """FastAPI dependency enforcing valid Bearer API-key authentication."""

    token = extract_bearer_token(authorization)
    try:
        return await auth_service.authenticate(token)
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
