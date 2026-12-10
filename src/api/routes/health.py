from typing import Annotated

import pandas as pd
from fastapi import APIRouter, Depends

from src.api.dependencies import get_app_settings, get_dataframe
from src.config import Settings
from src.schemas import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Service health and readiness check")
def health_check(
    settings: Annotated[Settings, Depends(get_app_settings)],
    df: Annotated[pd.DataFrame, Depends(get_dataframe)],
) -> HealthResponse:
    """Return service readiness metadata without exposing sensitive configuration."""
    # Depending on get_dataframe ensures /health returns 503 if dataset startup failed.
    return HealthResponse(
        status="ok",
        patient_count=int(len(df)),
        model=settings.gemini_model,
        # Report readiness as a boolean so the raw API key is never exposed.
        api_key_configured=settings.is_api_key_configured,
    )
