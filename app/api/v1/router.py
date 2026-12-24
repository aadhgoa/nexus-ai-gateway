from fastapi import APIRouter

from app.api.v1.endpoints import chat, health, metrics
from app.core.config import get_settings

api_router = APIRouter()

api_router.include_router(health.router)
api_router.include_router(metrics.router)
api_router.include_router(chat.router, prefix=get_settings().API_V1_PREFIX)
