import ast
from pathlib import Path

import pytest
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_settings_defaults_and_env_override(monkeypatch, tmp_path: Path) -> None:
    from src.config import Settings, get_settings

    for var in ("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_TIMEOUT_SECONDS", "PATIENT_DATA_PATH", "MAX_AGENT_STEPS"):
        monkeypatch.delenv(var, raising=False)

    defaults = Settings(_env_file=None)
    assert defaults.gemini_api_key == ""
    assert defaults.gemini_model == "gemini-3.8-flash"
    assert defaults.gemini_timeout_seconds == 45.0
    assert defaults.patient_data_path == "patient_data.csv"
    assert defaults.max_agent_steps == 10

    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_MODEL=gemini-4-hydrogen\n"
        "GEMINI_TIMEOUT_SECONDS=60.5\n"
        "PATIENT_DATA_PATH=/tmp/custom_patients.csv\n"
        "MAX_AGENT_STEPS=15\n",
        encoding="utf-8",
    )
    from_file = Settings(_env_file=env_file)
    assert from_file.gemini_model == "gemini-4-hydrogen"
    assert from_file.gemini_timeout_seconds == 60.5
    assert from_file.patient_data_path == "/tmp/custom_patients.csv"
    assert from_file.max_agent_steps == 15

    monkeypatch.setenv("GEMINI_MODEL", "gemini-override")
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", "30")
    monkeypatch.setenv("PATIENT_DATA_PATH", "override.csv")
    monkeypatch.setenv("MAX_AGENT_STEPS", "20")
    overridden = get_settings()
    assert overridden.gemini_model == "gemini-override"
    assert overridden.gemini_timeout_seconds == 30.0
    assert overridden.patient_data_path == "override.csv"
    assert overridden.max_agent_steps == 20

    monkeypatch.setenv("GEMINI_MODEL", "   ")
    monkeypatch.setenv("PATIENT_DATA_PATH", "")
    blank_fallback = Settings(_env_file=None)
    assert blank_fallback.gemini_model == "gemini-3.8-flash"
    assert blank_fallback.patient_data_path == "patient_data.csv"

    for bad_steps in (0, 26, True):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, max_agent_steps=bad_steps)

    for bad_timeout in (0, -5, 301, True):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, gemini_timeout_seconds=bad_timeout)


@pytest.mark.parametrize(
    ("raw_key", "expected"),
    [
        ("", False),
        ("   ", False),
        ("your_gemini_api_key_here", False),
        ("YOUR_API_KEY_HERE", False),
        ("your_api_key_here", False),
        ("synthetic-valid-api-key-012345", True),
    ],
)
def test_settings_api_key_validation(monkeypatch, raw_key: str, expected: bool) -> None:
    from src.config import Settings, get_settings

    monkeypatch.setenv("GEMINI_API_KEY", raw_key)
    settings = Settings(_env_file=None)
    assert settings.is_api_key_configured is expected
    assert get_settings().is_api_key_configured is expected


def test_pydantic_schemas_validation() -> None:
    from src.schemas import (
        AgentQueryRequest,
        AgentResponse,
        EDASummaryResponse,
        ErrorResponse,
        HealthResponse,
        MissedAppointmentsRequest,
        PatientAnalysisRequest,
        PatientListResponse,
        PatientRecord,
    )

    health = HealthResponse(patient_count=100, model="gemini-3.8-flash", api_key_configured=False)
    assert health.status == "ok"
    assert health.patient_count == 100
    assert health.api_key_configured is False
    with pytest.raises(ValidationError):
        HealthResponse(patient_count=-1, model="gemini-3.8-flash", api_key_configured=False)

    eda = EDASummaryResponse(
        total_patients=100,
        missed_appointment_count=15,
        diagnosis_distribution={"Type 2 Diabetes": 25},
        missing_values={"notes": 0},
    )
    assert eda.total_patients == 100
    assert eda.missed_appointment_count == 15

    record = PatientRecord(
        patient_id="P0018",
        patient_name="Lakshmi Menon",
        age=36,
        gender="Female",
        diagnosis="Heart Failure",
        current_medication="Furosemide 40mg",
        lab_test="BNP",
        lab_value=952.3,
        lab_unit="pg/mL",
        last_visit_date="2024-07-27",
        next_scheduled_visit="2024-09-10",
        days_since_last_visit=157,
        missed_last_appointment="Yes",
        vitals_bp_systolic=160,
        vitals_bp_diastolic=87,
        vitals_heart_rate=85,
        vitals_spo2=92,
        notes=None,
    )
    assert record.notes is None
    with pytest.raises(ValidationError):
        PatientRecord(
            patient_id="P0018",
            patient_name="Lakshmi Menon",
            age=-5,
            gender="Female",
            diagnosis="Heart Failure",
        )

    patient_list = PatientListResponse(patients=[record])
    assert patient_list.count == 1
    assert len(patient_list.patients) == 1
    assert PatientListResponse(count=0, patients=[]).count == 0
    with pytest.raises(ValidationError):
        PatientListResponse(count=-1, patients=[])

    analysis_req = PatientAnalysisRequest(patient_id="  P0001  ")
    assert analysis_req.patient_id == "P0001"
    assert analysis_req.max_steps == 10
    assert analysis_req.model is None

    assert PatientAnalysisRequest(patient_id="P0001", max_steps=1).max_steps == 1
    assert PatientAnalysisRequest(patient_id="P0001", max_steps=25).max_steps == 25

    for bad_id in ("", "   ", "\t\n", 123):
        with pytest.raises(ValidationError):
            PatientAnalysisRequest(patient_id=bad_id)

    for bad_steps in (0, -1, 26, True):
        with pytest.raises(ValidationError):
            PatientAnalysisRequest(patient_id="P0001", max_steps=bad_steps)

    missed_req = MissedAppointmentsRequest()
    assert missed_req.max_steps == 10
    with pytest.raises(ValidationError):
        MissedAppointmentsRequest(max_steps=26)
    with pytest.raises(ValidationError):
        MissedAppointmentsRequest(max_steps=False)

    query_req = AgentQueryRequest(prompt="  Identify high-risk diabetic patients.  ", max_steps=5)
    assert query_req.prompt == "Identify high-risk diabetic patients."
    assert query_req.max_steps == 5
    for bad_prompt in ("", "   ", "\n\t ", 456):
        with pytest.raises(ValidationError):
            AgentQueryRequest(prompt=bad_prompt)
    with pytest.raises(ValidationError):
        AgentQueryRequest(prompt="Check labs", max_steps=True)

    agent_resp = AgentResponse(
        response="Risk Level: High",
        model_used="gemini-3.8-flash",
        patient_id="P0001",
        steps_taken=2,
        tools_called=["get_patient_record"],
    )
    assert agent_resp.tools_called == ["get_patient_record"]

    err_resp = ErrorResponse(detail="Patient P9999 not found", error_code="NOT_FOUND")
    assert err_resp.detail == "Patient P9999 not found"


def test_config_and_schemas_decoupled() -> None:
    forbidden_roots = {"pandas", "fastapi", "google", "src"}
    for rel_path in ("src/config.py", "src/schemas.py"):
        tree = ast.parse((PROJECT_ROOT / rel_path).read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert not (imported & forbidden_roots), f"{rel_path} has forbidden imports: {imported & forbidden_roots}"
