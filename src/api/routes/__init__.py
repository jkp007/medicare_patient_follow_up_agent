from fastapi import APIRouter

from src.api.routes.agent import router as agent_router
from src.api.routes.health import router as health_router
from src.api.routes.patients import router as patients_router

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(patients_router)
api_router.include_router(agent_router)

__all__ = ["api_router", "health_router"]
