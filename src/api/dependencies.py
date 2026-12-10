from collections.abc import Callable
from typing import Annotated

import pandas as pd
from fastapi import Depends, HTTPException, Request, status
from google import genai
from google.genai import types

from src.config import Settings, get_settings


def build_genai_client(settings: Settings) -> genai.Client:
    """Create a Gemini client with bounded upstream timeout and transient-error retries."""
    # HttpOptions expects timeout in milliseconds; clamp to >= 1ms to avoid zero/negative values.
    http_options = types.HttpOptions(
        timeout=max(1, round(settings.gemini_timeout_seconds * 1000)),
        retry_options=types.HttpRetryOptions(
            attempts=2,
            initial_delay=1.0,
            max_delay=4.0,
            http_status_codes=[429, 500, 502, 503],
        ),
    )
    # Strip whitespace/newlines from .env values before passing to the SDK.
    return genai.Client(api_key=settings.gemini_api_key.strip(), http_options=http_options)


def get_app_settings(request: Request) -> Settings:
    """Return the Settings instance attached to FastAPI application state."""
    settings = getattr(request.app.state, "settings", None)
    if settings is None:
        # Lazily populate if a route is invoked without create_app()/lifespan setup.
        settings = get_settings()
        request.app.state.settings = settings
    return settings


def get_dataframe(request: Request) -> pd.DataFrame:
    """Return the lifespan-loaded patient DataFrame from application state."""
    df = getattr(request.app.state, "df", None)
    if df is None:
        # Fail fast with 503 when lifespan has not loaded the dataset.
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Patient dataset is not loaded.",
        )
    return df


def get_tool_registry(request: Request) -> dict[str, Callable]:
    """Return the lifespan-initialized clinical tool registry."""
    registry = getattr(request.app.state, "tool_registry", None)
    if registry is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Clinical tool registry is not initialized.",
        )
    return registry


def get_genai_client(
    request: Request,
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> genai.Client:
    """Return a configured Gemini client or raise 503 if GEMINI_API_KEY is missing/placeholder."""
    # Gate LLM routes on key configuration so non-LLM routes remain available without a key.
    if not settings.is_api_key_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Gemini API key is not configured. Set a valid GEMINI_API_KEY in .env.",
        )
    client = getattr(request.app.state, "genai_client", None)
    if client is None:
        # Lazily build and cache the client if lifespan did not pre-initialize it.
        client = build_genai_client(settings)
        request.app.state.genai_client = client
    return client
