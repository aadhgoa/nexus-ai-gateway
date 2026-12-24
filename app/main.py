import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.v1.router import api_router
from app.core.config import get_settings
from app.observability.metrics import GatewayMetrics
from app.observability.middleware import ObservabilityMiddleware

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(
    app: FastAPI,
) -> AsyncIterator[None]:

    settings = get_settings()

    logger.info(
        "Starting %s version %s",
        settings.APP_NAME,
        settings.APP_VERSION,
    )

    # Shared resources will be initialized here later:
    # PostgreSQL connection pool
    # Redis client
    # OpenTelemetry instrumentation

    yield

    # Gracefully close shared resources here later.

    logger.info("Shutting down Nexus AI Gateway")


def create_application() -> FastAPI:
    settings = get_settings()

    application = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="Unified multi-provider AI Gateway",
        lifespan=lifespan,
    )

    application.state.metrics = GatewayMetrics()
    application.add_middleware(ObservabilityMiddleware)
    application.include_router(api_router)

    return application


app = create_application()
