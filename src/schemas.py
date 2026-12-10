from typing import Annotated, Self

from pydantic import BaseModel, Field, StringConstraints, field_validator, model_validator

# Strips surrounding whitespace before checking length so blank/whitespace-only strings are rejected.
NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class _AgentRequestBase(BaseModel):
    """Shared execution bounds and optional model override for agent requests."""

    max_steps: int = Field(default=10, ge=1, le=25)
    model: NonEmptyStr | None = None

    @field_validator("max_steps", mode="before")
    @classmethod
    def _reject_bool_steps(cls, value: object) -> object:
        # Guard against Python's bool-is-int inheritance silently accepting True/False as 1/0.
        if isinstance(value, bool):
            raise ValueError("max_steps must be an integer")
        return value


class HealthResponse(BaseModel):
    """Service readiness payload without exposing secrets."""

    status: str = "ok"
    patient_count: int = Field(ge=0)
    model: str
    api_key_configured: bool


class EDASummaryResponse(BaseModel):
    """Exploratory data analysis summary matching get_eda_summary output."""

    total_patients: int = Field(ge=0)
    missed_appointment_count: int = Field(ge=0)
    diagnosis_distribution: dict[str, int]
    missing_values: dict[str, int]


class PatientRecord(BaseModel):
    """Normalized clinical record for a single patient."""

    patient_id: str
    patient_name: str
    age: int = Field(ge=0)
    gender: str
    diagnosis: str
    current_medication: str | None = None
    lab_test: str | None = None
    lab_value: float | None = None
    lab_unit: str | None = None
    last_visit_date: str | None = None
    next_scheduled_visit: str | None = None
    days_since_last_visit: int | None = None
    missed_last_appointment: str | None = None
    vitals_bp_systolic: int | None = None
    vitals_bp_diastolic: int | None = None
    vitals_heart_rate: int | None = None
    vitals_spo2: int | None = None
    notes: str | None = None


class PatientListResponse(BaseModel):
    """Collection of patient records with total count."""

    count: int = Field(default=0, ge=0)
    patients: list[PatientRecord]

    @model_validator(mode="after")
    def _populate_count(self) -> Self:
        # Auto-compute count when omitted, while honoring an explicit caller-supplied count.
        if "count" not in self.model_fields_set:
            self.count = len(self.patients)
        return self


class PatientAnalysisRequest(_AgentRequestBase):
    """Request payload for Task 4 single-patient clinical analysis."""

    patient_id: NonEmptyStr


class MissedAppointmentsRequest(_AgentRequestBase):
    """Request payload for Task 5 missed-appointment prioritization."""


class AgentQueryRequest(_AgentRequestBase):
    """Request payload for ad-hoc clinical agent queries."""

    prompt: NonEmptyStr


class AgentResponse(BaseModel):
    """Structured response from an autonomous clinical agent run."""

    response: str
    model_used: str
    patient_id: str | None = None
    steps_taken: int | None = Field(default=None, ge=0)
    tools_called: list[str] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    """Structured API error payload."""

    detail: str
    error_code: str | None = None

