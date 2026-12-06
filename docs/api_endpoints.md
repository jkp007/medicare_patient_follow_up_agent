# MediCare Patient Follow-Up Agent API — Endpoints & Test Results

- **Base URL:** `http://127.0.0.1:8000`
- **OpenAPI Spec:** `http://127.0.0.1:8000/openapi.json` (OpenAPI `3.1.0`, API Version `0.1.0`)
- **Interactive Docs:** `http://127.0.0.1:8000/docs` (Swagger UI) · `http://127.0.0.1:8000/redoc` (ReDoc)
- **Tested At:** `2026-12-04T17:36:00+05:30`

> [!NOTE]
> The 5 data/health `GET` endpoints returned `200 OK` during live testing. The 3 `POST /api/v1/agent/*` endpoints returned `503 Service Unavailable` because `GEMINI_API_KEY` is not currently configured in `.env` (`api_key_configured: false` in `/health`). Set a valid `GEMINI_API_KEY` in `.env` and restart the server to enable the agent endpoints.

---

## Endpoint Summary

| Method | Path | Tag | Live Test Status | Description |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/health` | Health | `200 OK` | Service health and readiness check |
| `GET` | `/api/v1/eda` | Patients | `200 OK` | Dataset exploratory data analysis summary |
| `GET` | `/api/v1/patients` | Patients | `200 OK` | Filter patient clinical records |
| `GET` | `/api/v1/patients/missed` | Patients | `200 OK` | List patients who missed their last appointment |
| `GET` | `/api/v1/patients/{patient_id}` | Patients | `200 OK` / `404 Not Found` | Get a single patient record |
| `POST` | `/api/v1/agent/analyze-patient` | Agent | `503 Service Unavailable` | Analyze a single patient with the follow-up agent |
| `POST` | `/api/v1/agent/missed-appointments` | Agent | `503 Service Unavailable` | Prioritize follow-ups for missed-appointment patients |
| `POST` | `/api/v1/agent/query` | Agent | `503 Service Unavailable` | Run an ad-hoc clinical query through the agent |

---

## 1. Health

### `GET /health`

Return service readiness metadata without exposing sensitive configuration.

- **Parameters:** None

#### Example Request

```bash
curl -sS http://127.0.0.1:8000/health
```

#### Live Test Result (`200 OK`)

```json
{
  "status": "ok",
  "patient_count": 100,
  "model": "gemini-3.8-flash",
  "api_key_configured": false
}
```

---

## 2. Patients

### `GET /api/v1/eda`

Return dataset-level counts, diagnosis distribution, and missing value counts.

- **Parameters:** None

#### Example Request

```bash
curl -sS http://127.0.0.1:8000/api/v1/eda
```

#### Live Test Result (`200 OK`)

```json
{
  "total_patients": 100,
  "missed_appointment_count": 15,
  "diagnosis_distribution": {
    "Heart Failure": 12,
    "Hypothyroidism": 9,
    "Hypertension, Anemia": 8,
    "COPD": 7,
    "Osteoarthritis": 7,
    "Type 2 Diabetes, Hypertension": 7,
    "Depression": 7,
    "Type 2 Diabetes": 6,
    "COPD, Heart Failure": 6,
    "Asthma": 6,
    "Anemia": 6,
    "Hypertension, Heart Failure": 5,
    "Chronic Kidney Disease": 5,
    "Hypertension": 5,
    "Type 2 Diabetes, CKD": 4
  },
  "missing_values": {
    "patient_id": 0,
    "patient_name": 0,
    "age": 0,
    "gender": 0,
    "diagnosis": 0,
    "current_medication": 0,
    "lab_test": 0,
    "lab_value": 0,
    "lab_unit": 0,
    "last_visit_date": 0,
    "next_scheduled_visit": 0,
    "days_since_last_visit": 0,
    "missed_last_appointment": 0,
    "vitals_bp_systolic": 0,
    "vitals_bp_diastolic": 0,
    "vitals_heart_rate": 0,
    "vitals_spo2": 0,
    "notes": 0
  }
}
```

---

### `GET /api/v1/patients`

Search patient records using clinical filtering parameters. All query parameters are optional and combined with logical AND.

#### Query Parameters

| Name | Type | Default | Constraints | Description |
| :--- | :--- | :--- | :--- | :--- |
| `diagnosis` | `string` | `""` | — | Substring/filter on patient diagnosis |
| `lab_test` | `string \| null` | `null` | — | Filter by lab test name (e.g., `HbA1c`) |
| `min_lab_value` | `number \| null` | `null` | — | Minimum lab value |
| `max_lab_value` | `number \| null` | `null` | — | Maximum lab value |
| `min_bp_systolic` | `integer \| null` | `null` | `>= 0` | Minimum systolic blood pressure |
| `max_spo2` | `integer \| null` | `null` | `0 <= x <= 100` | Maximum SpO2 percentage |
| `min_age` | `integer \| null` | `null` | `>= 0` | Minimum patient age |

#### Example Request

```bash
curl -sS "http://127.0.0.1:8000/api/v1/patients?diagnosis=Diabetes&min_age=50"
```

#### Live Test Result (`200 OK`)

Returned `11` matching patients (truncated to first record below):

```json
{
  "count": 11,
  "patients": [
    {
      "patient_id": "P0001",
      "patient_name": "Aarav Sharma",
      "age": 68,
      "gender": "Male",
      "diagnosis": "Type 2 Diabetes",
      "current_medication": "Metformin 500mg",
      "lab_test": "HbA1c",
      "lab_value": 9.9,
      "lab_unit": "%",
      "last_visit_date": "2024-04-24",
      "next_scheduled_visit": "2024-06-08",
      "days_since_last_visit": 251,
      "missed_last_appointment": "No",
      "vitals_bp_systolic": 174,
      "vitals_bp_diastolic": 70,
      "vitals_heart_rate": 95,
      "vitals_spo2": 96,
      "notes": "Patient reports good medication adherence."
    }
  ]
}
```

- **Error Responses:** `422 Unprocessable Entity` (`HTTPValidationError`) if constraints (e.g., `max_spo2 > 100` or `min_age < 0`) are violated.

---

### `GET /api/v1/patients/missed`

Return patients who missed their last appointment, sorted and optionally limited.

#### Query Parameters

| Name | Type | Default | Constraints | Description |
| :--- | :--- | :--- | :--- | :--- |
| `sort_by` | `string` | `"days_since_last_visit"` | — | Field name to sort results by |
| `descending` | `boolean` | `true` | — | Sort descending (`true`) or ascending (`false`) |
| `limit` | `integer \| null` | `null` | `>= 0` | Maximum number of records to return |

#### Example Request

```bash
curl -sS "http://127.0.0.1:8000/api/v1/patients/missed?limit=2"
```

#### Live Test Result (`200 OK`)

```json
{
  "count": 2,
  "patients": [
    {
      "patient_id": "P0099",
      "patient_name": "Paramita Chatterjee",
      "age": 70,
      "gender": "Male",
      "diagnosis": "Type 2 Diabetes, Hypertension",
      "current_medication": "Metformin 500mg, Amlodipine 5mg",
      "lab_test": "HbA1c",
      "lab_value": 9.8,
      "lab_unit": "%",
      "last_visit_date": "2024-01-26",
      "next_scheduled_visit": "2024-03-26",
      "days_since_last_visit": 340,
      "missed_last_appointment": "Yes",
      "vitals_bp_systolic": 121,
      "vitals_bp_diastolic": 101,
      "vitals_heart_rate": 71,
      "vitals_spo2": 91,
      "notes": "Awaiting specialist report."
    },
    {
      "patient_id": "P0066",
      "patient_name": "Angela Pereira",
      "age": 37,
      "gender": "Male",
      "diagnosis": "Type 2 Diabetes, CKD",
      "current_medication": "Insulin Glargine 10U, Losartan 50mg",
      "lab_test": "HbA1c",
      "lab_value": 10.1,
      "lab_unit": "%",
      "last_visit_date": "2024-02-13",
      "next_scheduled_visit": "2024-03-29",
      "days_since_last_visit": 322,
      "missed_last_appointment": "Yes",
      "vitals_bp_systolic": 158,
      "vitals_bp_diastolic": 103,
      "vitals_heart_rate": 96,
      "vitals_spo2": 99,
      "notes": "Referred to specialist for further evaluation."
    }
  ]
}
```

---

### `GET /api/v1/patients/{patient_id}`

Return a single normalized patient record or `404` when not found.

#### Path Parameters

| Name | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `patient_id` | `string` | Yes | Patient identifier (e.g., `P0001`) |

#### Example Request (Valid ID)

```bash
curl -sS http://127.0.0.1:8000/api/v1/patients/P0001
```

#### Live Test Result (`200 OK`)

```json
{
  "patient_id": "P0001",
  "patient_name": "Aarav Sharma",
  "age": 68,
  "gender": "Male",
  "diagnosis": "Type 2 Diabetes",
  "current_medication": "Metformin 500mg",
  "lab_test": "HbA1c",
  "lab_value": 9.9,
  "lab_unit": "%",
  "last_visit_date": "2024-04-24",
  "next_scheduled_visit": "2024-06-08",
  "days_since_last_visit": 251,
  "missed_last_appointment": "No",
  "vitals_bp_systolic": 174,
  "vitals_bp_diastolic": 70,
  "vitals_heart_rate": 95,
  "vitals_spo2": 96,
  "notes": "Patient reports good medication adherence."
}
```

#### Example Request (Missing ID)

```bash
curl -sS http://127.0.0.1:8000/api/v1/patients/P9999
```

#### Live Test Result (`404 Not Found`)

```json
{
  "detail": "Patient P9999 not found",
  "error_code": "NOT_FOUND"
}
```

---

## 3. Agent

All `/api/v1/agent/*` endpoints return an `AgentResponse` (`response`, `model_used`, `steps_taken`, `tools_called`) on `200 OK`, `422 Unprocessable Entity` on validation errors, `502 Bad Gateway` on upstream Gemini errors, and `503 Service Unavailable` when `GEMINI_API_KEY` is missing.

### `POST /api/v1/agent/analyze-patient`

Run Task 4 clinical risk analysis and follow-up planning for a single patient.

#### Request Body (`PatientAnalysisRequest`, required)

| Field | Type | Required | Default | Constraints | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `patient_id` | `string` | Yes | — | `minLength: 1` | Target patient ID |
| `max_steps` | `integer` | No | `10` | `1 <= x <= 25` | Maximum agent tool-calling steps |
| `model` | `string \| null` | No | `null` | `minLength: 1` | Optional Gemini model override |

#### Example Request

```bash
curl -sS -X POST http://127.0.0.1:8000/api/v1/agent/analyze-patient \
  -H "Content-Type: application/json" \
  -d '{"patient_id": "P0001", "max_steps": 5}'
```

#### Live Test Result (`503 Service Unavailable`)

```json
{
  "detail": "Gemini API key is not configured. Set a valid GEMINI_API_KEY in .env.",
  "error_code": "SERVICE_UNAVAILABLE"
}
```

---

### `POST /api/v1/agent/missed-appointments`

Prioritize follow-ups for missed-appointment patients (Task 5).

#### Request Body (`MissedAppointmentsRequest`, optional / nullable)

| Field | Type | Required | Default | Constraints | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `max_steps` | `integer` | No | `10` | `1 <= x <= 25` | Maximum agent tool-calling steps |
| `model` | `string \| null` | No | `null` | `minLength: 1` | Optional Gemini model override |

#### Example Request

```bash
curl -sS -X POST http://127.0.0.1:8000/api/v1/agent/missed-appointments \
  -H "Content-Type: application/json" \
  -d '{"max_steps": 5}'
```

#### Live Test Result (`503 Service Unavailable`)

```json
{
  "detail": "Gemini API key is not configured. Set a valid GEMINI_API_KEY in .env.",
  "error_code": "SERVICE_UNAVAILABLE"
}
```

---

### `POST /api/v1/agent/query`

Run an ad-hoc clinical query through the autonomous agent.

#### Request Body (`AgentQueryRequest`, required)

| Field | Type | Required | Default | Constraints | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `prompt` | `string` | Yes | — | `minLength: 1` | Natural-language clinical question |
| `max_steps` | `integer` | No | `10` | `1 <= x <= 25` | Maximum agent tool-calling steps |
| `model` | `string \| null` | No | `null` | `minLength: 1` | Optional Gemini model override |

#### Example Request

```bash
curl -sS -X POST http://127.0.0.1:8000/api/v1/agent/query \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Which diabetic patients have HbA1c above 9?", "max_steps": 5}'
```

#### Live Test Result (`503 Service Unavailable`)

```json
{
  "detail": "Gemini API key is not configured. Set a valid GEMINI_API_KEY in .env.",
  "error_code": "SERVICE_UNAVAILABLE"
}
```
