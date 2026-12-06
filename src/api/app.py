from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.api.dependencies import build_genai_client
from src.api.routes import api_router, health_router
from src.config import PROJECT_ROOT, Settings, get_settings
from src.data_loader import load_data
from src.schemas import ErrorResponse
from src.tools import build_tool_registry

_STATUS_ERROR_CODES = {
    404: "NOT_FOUND",
    502: "UPSTREAM_LLM_ERROR",
    503: "SERVICE_UNAVAILABLE",
}


def _resolve_data_path(raw_path: str) -> str:
    """Resolve relative dataset paths against PROJECT_ROOT when not found in cwd."""
    path = Path(raw_path)
    if path.is_absolute() or path.is_file():
        return str(path)
    candidate = PROJECT_ROOT / path
    return str(candidate) if candidate.is_file() else str(path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load dataset, build pure-Python tool registry, and lazily init Gemini client."""
    settings: Settings = getattr(app.state, "settings", None) or get_settings()
    app.state.settings = settings
    df = load_data(_resolve_data_path(settings.patient_data_path))
    app.state.df = df
    app.state.tool_registry = build_tool_registry(df)
    app.state.genai_client = (
        build_genai_client(settings)
        if settings.is_api_key_configured
        else None
    )
    try:
        yield
    finally:
        app.state.genai_client = None


async def _http_exception_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Normalize HTTP errors into ErrorResponse JSON payloads."""
    error_code = getattr(exc, "error_code", None) or _STATUS_ERROR_CODES.get(exc.status_code)
    detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
    payload = ErrorResponse(detail=detail, error_code=error_code).model_dump()
    return JSONResponse(status_code=exc.status_code, content=payload, headers=exc.headers)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the MediCare Follow-Up FastAPI application."""
    resolved_settings = settings or get_settings()
    application = FastAPI(
        title="MediCare Patient Follow-Up Agent API",
        version="0.1.0",
        description="REST API exposing patient dataset EDA, clinical queries, and Gemini-powered follow-up workflows.",
        lifespan=lifespan,
    )
    application.state.settings = resolved_settings
    application.add_exception_handler(StarletteHTTPException, _http_exception_handler)
    application.include_router(health_router)
    application.include_router(api_router)
    return application


app = create_app()
