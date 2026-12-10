from typing import Annotated

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.dependencies import get_dataframe
from src.data_loader import get_eda_summary
from src.schemas import EDASummaryResponse, ErrorResponse, PatientListResponse, PatientRecord
from src.tools import (
    get_missed_appointment_patients,
    get_patient_record,
    search_patients_by_diagnosis,
)

router = APIRouter(tags=["Patients"])


@router.get("/eda", response_model=EDASummaryResponse, summary="Dataset exploratory data analysis summary")
def read_eda_summary(df: Annotated[pd.DataFrame, Depends(get_dataframe)]) -> EDASummaryResponse:
    """Return dataset-level counts, diagnosis distribution, and missing value counts."""
    # Computed directly in Python from the lifespan-loaded DataFrame (no LLM call).
    return EDASummaryResponse(**get_eda_summary(df))


@router.get("/patients", response_model=PatientListResponse, summary="Filter patient clinical records")
def list_patients(
    df: Annotated[pd.DataFrame, Depends(get_dataframe)],
    diagnosis: str = "",
    lab_test: str | None = None,
    min_lab_value: float | None = None,
    max_lab_value: float | None = None,
    min_bp_systolic: Annotated[int | None, Query(ge=0)] = None,
    max_spo2: Annotated[int | None, Query(ge=0, le=100)] = None,
    min_age: Annotated[int | None, Query(ge=0)] = None,
) -> PatientListResponse:
    """Search patient records using pure-Python clinical filtering tools."""
    # FastAPI Query constraints above enforce valid clinical bounds before filtering.
    records = search_patients_by_diagnosis(
        df,
        diagnosis=diagnosis,
        lab_test=lab_test,
        min_lab_value=min_lab_value,
        max_lab_value=max_lab_value,
        min_bp_systolic=min_bp_systolic,
        max_spo2=max_spo2,
        min_age=min_age,
    )
    return PatientListResponse(patients=[PatientRecord(**record) for record in records])


# FastAPI matches routes in registration order: register /patients/missed before
# /patients/{patient_id} so "missed" is not captured as a patient_id path parameter.
@router.get(
    "/patients/missed",
    response_model=PatientListResponse,
    summary="List patients who missed their last appointment",
)
def list_missed_patients(
    df: Annotated[pd.DataFrame, Depends(get_dataframe)],
    sort_by: str = "days_since_last_visit",
    descending: bool = True,
    limit: Annotated[int | None, Query(ge=0)] = None,
) -> PatientListResponse:
    """Return patients who missed their last appointment, sorted and optionally limited."""
    records = get_missed_appointment_patients(
        df,
        sort_by=sort_by,
        descending=descending,
        limit=limit,
    )
    return PatientListResponse(patients=[PatientRecord(**record) for record in records])


@router.get(
    "/patients/{patient_id}",
    response_model=PatientRecord,
    responses={404: {"model": ErrorResponse}},
    summary="Get a single patient record",
)
def read_patient(
    patient_id: str,
    df: Annotated[pd.DataFrame, Depends(get_dataframe)],
) -> PatientRecord:
    """Return a single normalized patient record or 404 when not found."""
    # get_patient_record signals missing IDs via an "error" key rather than raising.
    record = get_patient_record(df, patient_id)
    if "error" in record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=record["error"])
    return PatientRecord(**record)
