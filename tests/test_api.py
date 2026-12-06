from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.dependencies import build_genai_client, get_genai_client
from src.config import Settings
from src.schemas import (
    AgentResponse,
    EDASummaryResponse,
    ErrorResponse,
    HealthResponse,
    PatientListResponse,
    PatientRecord,
)
from tests.conftest import SYNTHETIC_API_KEY, make_text_response, make_tool_call_response


def test_health_endpoint(api_client: TestClient, configured_settings: Settings) -> None:
    response = api_client.get("/health")
    assert response.status_code == 200
    payload = HealthResponse.model_validate(response.json())
    assert payload.status == "ok"
    assert payload.patient_count == 100
    assert payload.model == "gemini-3.8-flash"
    assert payload.api_key_configured is False
    assert "your_gemini_api_key_here" not in response.text

    configured_app = create_app(settings=configured_settings)
    with TestClient(configured_app) as configured_client:
        configured_resp = configured_client.get("/health")
        assert configured_resp.status_code == 200
        configured_payload = HealthResponse.model_validate(configured_resp.json())
        assert configured_payload.api_key_configured is True
        assert SYNTHETIC_API_KEY not in configured_resp.text


def test_eda_endpoint(api_client: TestClient) -> None:
    response = api_client.get("/api/v1/eda")
    assert response.status_code == 200
    summary = EDASummaryResponse.model_validate(response.json())
    assert summary.total_patients == 100
    assert summary.missed_appointment_count == 15
    assert sum(summary.diagnosis_distribution.values()) == 100
    assert len(summary.missing_values) == 18


def test_search_patients_endpoint(api_client: TestClient) -> None:
    all_resp = api_client.get("/api/v1/patients")
    assert all_resp.status_code == 200
    all_patients = PatientListResponse.model_validate(all_resp.json())
    assert all_patients.count == 100

    response = api_client.get("/api/v1/patients", params={"diagnosis": "Diabetes", "min_age": 65})
    assert response.status_code == 200
    result = PatientListResponse.model_validate(response.json())
    assert result.count == len(result.patients) > 0
    for patient in result.patients:
        assert "diabetes" in patient.diagnosis.lower()
        assert patient.age >= 65

    lab_resp = api_client.get(
        "/api/v1/patients",
        params={"lab_test": "BNP", "min_lab_value": 900, "max_spo2": 96},
    )
    assert lab_resp.status_code == 200
    lab_result = PatientListResponse.model_validate(lab_resp.json())
    assert lab_result.count > 0
    for patient in lab_result.patients:
        assert patient.lab_test == "BNP"
        assert (patient.lab_value or 0.0) >= 900
        assert (patient.vitals_spo2 or 999) <= 96

    for bad_params in (
        {"min_age": "not-an-int"},
        {"min_lab_value": "not-a-float"},
        {"min_age": -1},
    ):
        invalid_resp = api_client.get("/api/v1/patients", params=bad_params)
        assert invalid_resp.status_code == 422


def test_get_missed_patients_endpoint(api_client: TestClient) -> None:
    response = api_client.get("/api/v1/patients/missed", params={"limit": 5})
    assert response.status_code == 200
    result = PatientListResponse.model_validate(response.json())
    assert result.count == 5
    assert len(result.patients) == 5
    assert all(p.missed_last_appointment == "Yes" for p in result.patients)
    assert result.patients[0].patient_id == "P0099"
    days = [p.days_since_last_visit for p in result.patients]
    assert days == sorted(days, reverse=True)

    all_missed_resp = api_client.get("/api/v1/patients/missed")
    assert all_missed_resp.status_code == 200
    all_missed = PatientListResponse.model_validate(all_missed_resp.json())
    assert all_missed.count == 15

    asc_resp = api_client.get(
        "/api/v1/patients/missed",
        params={"descending": False, "limit": 3},
    )
    assert asc_resp.status_code == 200
    asc_result = PatientListResponse.model_validate(asc_resp.json())
    asc_days = [p.days_since_last_visit for p in asc_result.patients]
    assert asc_days == sorted(asc_days)

    assert api_client.get("/api/v1/patients/missed", params={"limit": -1}).status_code == 422


def test_get_patient_by_id_found_and_not_found(api_client: TestClient) -> None:
    found_resp = api_client.get("/api/v1/patients/P0001")
    assert found_resp.status_code == 200
    patient = PatientRecord.model_validate(found_resp.json())
    assert patient.patient_id == "P0001"
    assert patient.patient_name == "Aarav Sharma"
    assert patient.lab_value == 9.9

    ci_resp = api_client.get("/api/v1/patients/p0001")
    assert ci_resp.status_code == 200
    assert PatientRecord.model_validate(ci_resp.json()).patient_id == "P0001"

    missing_resp = api_client.get("/api/v1/patients/P9999")
    assert missing_resp.status_code == 404
    err = ErrorResponse.model_validate(missing_resp.json())
    assert "P9999" in err.detail


def test_post_analyze_patient_endpoint(configured_settings: Settings) -> None:
    observed_records: list[dict] = []

    def fake_generate_content(*, model, contents, config):
        if len(contents) == 1:
            return make_tool_call_response([("get_patient_record", {"patient_id": "P0001"})])
        record = contents[-1].parts[0].function_response.response
        observed_records.append(record)
        return make_text_response(
            f"Risk Level: High\n"
            f"Key Clinical Findings: {record['patient_name']} ({record['patient_id']}) "
            f"has {record['diagnosis']} with {record['lab_test']} {record['lab_value']}{record['lab_unit']}.\n"
            f"Recommended Actions: Schedule urgent endocrinology and BP review.\n"
            f"Timeline: Within 48 hours."
        )

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate_content

    app = create_app(settings=configured_settings)
    app.dependency_overrides[get_genai_client] = lambda: mock_client
    try:
        with TestClient(app) as client:
            ok_resp = client.post("/api/v1/agent/analyze-patient", json={"patient_id": " p0001 "})
            assert ok_resp.status_code == 200
            body = AgentResponse.model_validate(ok_resp.json())
            assert body.patient_id == "P0001"
            assert body.model_used == "gemini-3.8-flash"
            assert body.steps_taken == 2
            assert body.tools_called == ["get_patient_record"]
            assert "Aarav Sharma" in body.response
            assert "Risk Level: High" in body.response
            assert len(observed_records) == 1
            assert observed_records[0]["lab_value"] == 9.9

            missing_resp = client.post("/api/v1/agent/analyze-patient", json={"patient_id": "P9999"})
            assert missing_resp.status_code == 404
            err = ErrorResponse.model_validate(missing_resp.json())
            assert "P9999" in err.detail
            assert mock_client.models.generate_content.call_count == 2

            assert client.post("/api/v1/agent/analyze-patient", json={"patient_id": "   "}).status_code == 422
            assert (
                client.post(
                    "/api/v1/agent/analyze-patient",
                    json={"patient_id": "P0001", "max_steps": 26},
                ).status_code
                == 422
            )
    finally:
        app.dependency_overrides.clear()


def test_post_missed_appointments_endpoint(agent_client_factory) -> None:
    observed_missed: list[list[dict]] = []

    def fake_generate_content(*, model, contents, config):
        if len(contents) == 1:
            return make_tool_call_response(
                [("get_missed_appointment_patients", {"sort_by": "days_since_last_visit", "descending": True})]
            )
        if len(contents) == 3:
            patients = contents[-1].parts[0].function_response.response["result"]
            observed_missed.append(patients)
            return make_tool_call_response([("get_patient_record", {"patient_id": patients[0]["patient_id"]})])
        top = contents[-1].parts[0].function_response.response
        return make_text_response(
            f"Prioritized Follow-Up ({len(observed_missed[0])} patients):\n"
            f"1. {top['patient_id']} ({top['patient_name']}) - Risk Level: High, Timeline: 24 hours."
        )

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = fake_generate_content

    with agent_client_factory(mock_client) as client:
        resp = client.post("/api/v1/agent/missed-appointments", json={})
        assert resp.status_code == 200
        body = AgentResponse.model_validate(resp.json())
        assert body.patient_id is None
        assert body.model_used == "gemini-3.8-flash"
        assert body.steps_taken == 3
        assert body.tools_called == ["get_missed_appointment_patients", "get_patient_record"]
        assert "P0099" in body.response
        assert len(observed_missed) == 1
        assert len(observed_missed[0]) == 15

        no_body_resp = client.post("/api/v1/agent/missed-appointments")
        assert no_body_resp.status_code == 200


def test_post_agent_query_validation_and_missing_key(
    api_client: TestClient,
    configured_settings: Settings,
) -> None:
    # Placeholder/unconfigured API key returns 503 with zero secret leakage
    for path, body in (
        ("/api/v1/agent/query", {"prompt": "List high-risk diabetic patients."}),
        ("/api/v1/agent/analyze-patient", {"patient_id": "P0001"}),
        ("/api/v1/agent/missed-appointments", {}),
    ):
        missing_key_resp = api_client.post(path, json=body)
        assert missing_key_resp.status_code == 503
        err = ErrorResponse.model_validate(missing_key_resp.json())
        assert err.detail
        assert "your_gemini_api_key_here" not in missing_key_resp.text

    # Blank / whitespace prompt rejected with 422 before calling the LLM
    configured_app = create_app(settings=configured_settings)
    with TestClient(configured_app) as configured_client:
        for bad_payload in ({"prompt": ""}, {"prompt": "   \n\t "}):
            val_resp = configured_client.post("/api/v1/agent/query", json=bad_payload)
            assert val_resp.status_code == 422

    # Upstream LLM failure returns 502 without leaking configured API key
    failing_client = MagicMock()
    failing_client.models.generate_content.side_effect = RuntimeError(
        f"Upstream quota error using key {SYNTHETIC_API_KEY}"
    )

    app = create_app(settings=configured_settings)
    app.dependency_overrides[get_genai_client] = lambda: failing_client
    try:
        with TestClient(app) as client:
            bad_gw_resp = client.post(
                "/api/v1/agent/query",
                json={"prompt": "Summarize diabetic patients.", "model": "gemini-4-hydrogen"},
            )
            assert bad_gw_resp.status_code == 502
            err = ErrorResponse.model_validate(bad_gw_resp.json())
            assert err.detail
            assert SYNTHETIC_API_KEY not in bad_gw_resp.text

            # Success path with model override
            ok_client = MagicMock()
            ok_client.models.generate_content.side_effect = [
                make_tool_call_response([("search_patients_by_diagnosis", {"diagnosis": "Diabetes", "min_age": 65})]),
                make_text_response("Found older diabetic patients requiring follow-up."),
            ]
            app.dependency_overrides[get_genai_client] = lambda: ok_client
            ok_resp = client.post(
                "/api/v1/agent/query",
                json={"prompt": "Summarize older diabetic patients.", "model": "gemini-4-hydrogen", "max_steps": 4},
            )
            assert ok_resp.status_code == 200
            agent_body = AgentResponse.model_validate(ok_resp.json())
            assert agent_body.model_used == "gemini-4-hydrogen"
            assert agent_body.steps_taken == 2
            assert agent_body.tools_called == ["search_patients_by_diagnosis"]
            assert ok_client.models.generate_content.call_args.kwargs["model"] == "gemini-4-hydrogen"
    finally:
        app.dependency_overrides.clear()


def test_lifespan_resolves_relative_csv_against_project_root(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    rel_settings = Settings(
        _env_file=None,
        gemini_api_key="",
        patient_data_path="patient_data.csv",
    )
    app = create_app(settings=rel_settings)
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["patient_count"] == 100


def test_openapi_schema_lists_all_routes(api_client: TestClient) -> None:
    schema = api_client.app.openapi()
    expected_paths = {
        "/health",
        "/api/v1/eda",
        "/api/v1/patients",
        "/api/v1/patients/missed",
        "/api/v1/patients/{patient_id}",
        "/api/v1/agent/analyze-patient",
        "/api/v1/agent/missed-appointments",
        "/api/v1/agent/query",
    }
    assert expected_paths.issubset(set(schema["paths"]))


def test_agent_query_respects_max_steps_guard(agent_client_factory) -> None:
    looping_client = MagicMock()
    looping_client.models.generate_content.return_value = make_tool_call_response(
        [("get_patient_record", {"patient_id": "P0001"})]
    )

    with agent_client_factory(looping_client) as client:
        resp = client.post(
            "/api/v1/agent/query",
            json={"prompt": "Keep checking P0001.", "max_steps": 2},
        )
        assert resp.status_code == 200
        body = AgentResponse.model_validate(resp.json())
        assert body.steps_taken == 2
        assert body.tools_called == ["get_patient_record", "get_patient_record"]
        assert "max_steps (2)" in body.response


def test_genai_client_has_bounded_timeout_and_retry(configured_settings: Settings) -> None:
    custom_settings = configured_settings.model_copy(update={"gemini_timeout_seconds": 30.0})
    client = build_genai_client(custom_settings)
    http_opts = client._api_client._http_options
    assert http_opts.timeout == 30000
    assert http_opts.retry_options is not None
    assert http_opts.retry_options.attempts == 2
    assert http_opts.retry_options.http_status_codes == [429, 500, 502, 503]

    app = create_app(settings=custom_settings)
    with TestClient(app) as test_client:
        assert app.state.genai_client._api_client._http_options.timeout == 30000

        timeout_mock = MagicMock()
        timeout_mock.models.generate_content.side_effect = TimeoutError("upstream read timed out")
        app.dependency_overrides[get_genai_client] = lambda: timeout_mock
        try:
            resp = test_client.post("/api/v1/agent/query", json={"prompt": "Summarize diabetic patients."})
            assert resp.status_code == 502
            err = ErrorResponse.model_validate(resp.json())
            assert err.error_code == "UPSTREAM_LLM_ERROR"
            assert "timed out" in err.detail
        finally:
            app.dependency_overrides.clear()
