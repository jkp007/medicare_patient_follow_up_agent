from collections.abc import Callable
from typing import Annotated

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, status

from src.agent import (
    MISSED_APPOINTMENTS_PROMPT,
    build_single_patient_prompt,
    run_agent_with_metadata,
)
from src.api.dependencies import (
    get_app_settings,
    get_dataframe,
    get_genai_client,
    get_tool_registry,
)
from src.config import Settings
from src.schemas import (
    AgentQueryRequest,
    AgentResponse,
    ErrorResponse,
    MissedAppointmentsRequest,
    PatientAnalysisRequest,
)
from src.tools import TOOLS_SCHEMA, get_patient_record

# Shared OpenAPI error responses: 503 when Gemini/state is unready, 502 on upstream LLM failure.
router = APIRouter(
    prefix="/agent",
    tags=["Agent"],
    responses={
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)


def _resolve_max_steps(
    payload: PatientAnalysisRequest | MissedAppointmentsRequest | AgentQueryRequest,
    settings: Settings,
) -> int:
    # Use model_fields_set so only an explicitly provided max_steps overrides settings.max_agent_steps
    # (otherwise the schema's default value would mask the server-configured setting).
    return payload.max_steps if "max_steps" in payload.model_fields_set else settings.max_agent_steps


def _sanitize_error_detail(exc: Exception, settings: Settings) -> str:
    # Upstream SDK exceptions may embed the API key in URLs or headers; redact before returning 502.
    message = str(exc).strip() or "Upstream LLM service error."
    secret = settings.gemini_api_key.strip()
    if secret and secret in message:
        message = message.replace(secret, "[REDACTED]")
    return f"Upstream LLM request failed: {message}"


def _execute_agent(
    *,
    prompt: str,
    client: object,
    tool_registry: dict[str, Callable],
    settings: Settings,
    requested_model: str | None,
    max_steps: int,
    patient_id: str | None = None,
) -> AgentResponse:
    # Request-level model overrides the default configured model when provided.
    model_name = requested_model or settings.gemini_model
    try:
        result = run_agent_with_metadata(
            user_prompt=prompt,
            client=client,
            tools_schema=TOOLS_SCHEMA,
            tool_registry=tool_registry,
            model=model_name,
            max_steps=max_steps,
        )
    except Exception as exc:
        # Translate any upstream SDK/network failure into a sanitized 502 Bad Gateway.
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=_sanitize_error_detail(exc, settings),
        ) from exc

    return AgentResponse(
        response=result["response"],
        model_used=result["model_used"],
        patient_id=patient_id,
        steps_taken=result["steps_taken"],
        tools_called=result["tools_called"],
    )


@router.post(
    "/analyze-patient",
    response_model=AgentResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Analyze a single patient with the autonomous follow-up agent",
)
def analyze_patient(
    payload: PatientAnalysisRequest,
    df: Annotated[pd.DataFrame, Depends(get_dataframe)],
    tool_registry: Annotated[dict[str, Callable], Depends(get_tool_registry)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    client: Annotated[object, Depends(get_genai_client)],
) -> AgentResponse:
    """Run Task 4 clinical risk analysis and follow-up planning for a single patient."""
    # Validate the patient exists locally before invoking the LLM so unknown IDs fail fast with 404.
    record = get_patient_record(df, payload.patient_id)
    if "error" in record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=record["error"])
    # Use the normalized canonical patient_id in both the prompt and the API response.
    canonical_id = record["patient_id"]
    return _execute_agent(
        prompt=build_single_patient_prompt(canonical_id),
        client=client,
        tool_registry=tool_registry,
        settings=settings,
        requested_model=payload.model,
        max_steps=_resolve_max_steps(payload, settings),
        patient_id=canonical_id,
    )


@router.post(
    "/missed-appointments",
    response_model=AgentResponse,
    summary="Prioritize follow-ups for missed-appointment patients",
)
def analyze_missed_appointments(
    tool_registry: Annotated[dict[str, Callable], Depends(get_tool_registry)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    client: Annotated[object, Depends(get_genai_client)],
    payload: MissedAppointmentsRequest | None = None,
) -> AgentResponse:
    """Run Task 5 prioritization across all patients who missed their last appointment."""
    # Allow callers to POST with an empty body while still supporting optional model/max_steps.
    request_data = payload or MissedAppointmentsRequest()
    return _execute_agent(
        prompt=MISSED_APPOINTMENTS_PROMPT,
        client=client,
        tool_registry=tool_registry,
        settings=settings,
        requested_model=request_data.model,
        max_steps=_resolve_max_steps(request_data, settings),
    )


@router.post(
    "/query",
    response_model=AgentResponse,
    summary="Run an ad-hoc clinical query through the agent",
)
def query_agent(
    payload: AgentQueryRequest,
    tool_registry: Annotated[dict[str, Callable], Depends(get_tool_registry)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    client: Annotated[object, Depends(get_genai_client)],
) -> AgentResponse:
    """Execute a free-form clinical query using the patient tool registry."""
    return _execute_agent(
        prompt=payload.prompt,
        client=client,
        tool_registry=tool_registry,
        settings=settings,
        requested_model=payload.model,
        max_steps=_resolve_max_steps(payload, settings),
    )
