# MediCare Patient Follow-Up Agent

An autonomous **Agentic AI** clinical follow-up prototype and **FastAPI REST API** built with Python 3.12, `pandas`, `pydantic-settings`, and the Google GenAI SDK (`google-genai`). The system inspects anonymised outpatient records from `patient_data.csv`, orchestrates Gemini function-calling tools to evaluate clinical indicators (labs, vitals, medications, clinical notes, and appointment gaps), and produces prioritized follow-up care plans for the care coordination team.

---

## 1. Project Overview & Architectural Principles

MediCare Clinic manages chronic disease outpatients (including Type 2 Diabetes, Hypertension, Heart Failure, COPD, Chronic Kidney Disease, and Anemia). Patients who miss appointments or show worsening clinical metrics risk delayed intervention and avoidable readmissions.

This repository delivers **both** the modular production-style Python package + FastAPI REST API **and** a thin FastAPI-backed submission notebook under strict architectural principles:

- **LLM-Driven Autonomy (No Hardcoded Clinical Logic):** All risk thresholds, clinical interpretations, tool-selection decisions, and care-plan prioritizations are reasoned dynamically by Gemini via function calling (`google-genai`). Python tools and API handlers provide pure data retrieval, validation, and orchestration without hardcoded clinical rules.
- **Modular Coding & Strict Layer Boundaries (`src/`):**
  - `src/config.py` and `src/schemas.py` define typed environment configuration (`Settings`) and Pydantic v2 API contracts with **zero coupling** to `pandas`, `fastapi`, `google.genai`, or other `src.*` modules.
  - Core clinical modules (`src/data_loader.py`, `src/tools.py`, `src/agent.py`) stay free of `fastapi` and direct `pydantic` imports so they remain reusable across CLI and API layers.
- **FastAPI REST API (`src/api/`):** Exposes dataset EDA, filtered patient queries, and autonomous Gemini follow-up endpoints (`/health` and `/api/v1/*`) via `create_app()`, async `lifespan` state management, FastAPI `Depends(...)` dependency injection, synchronous `def` handlers executed on AnyIO's worker threadpool, and structured JSON error mapping (`404`, `422`, `502`, `503`).
- **FastAPI-Backed `<= 250`-Line Submission Notebook:** [`medicare_agent.ipynb`](medicare_agent.ipynb) launches the local FastAPI server (`uvicorn src.api.app:app`) over `subprocess` on a free `127.0.0.1` port with `atexit` and explicit shutdown, interacts exclusively over HTTP via `httpx` (`httpx>=0.27` is a runtime dependency in `pyproject.toml`), renders a 4-figure Seaborn EDA suite (`seaborn`, `matplotlib`), has zero `src/` imports, and contains **180 executable code lines** across 9 code cells (well below the 250-line cap, excluding Markdown cells and `#` comments).
- **TDD Workflow Across Modules, API & Notebook:** Modular unit, schema, FastAPI `TestClient`, and notebook validation suites (`tests/`) verify **42 automated tests** across 6 test files.

---

## 2. Directory Structure & File Responsibilities

```text
medicare-followup-agent/
├── pyproject.toml                  # Project metadata, runtime (incl. httpx>=0.29.0) & dev deps, pytest pythonpath
├── uv.lock                         # Locked dependency graph for reproducible uv environments
├── .python-version                 # Pins Python 3.12
├── .env.example                    # Template for GEMINI_API_KEY, GEMINI_MODEL, PATIENT_DATA_PATH
├── .gitignore                      # Excludes .env, .venv/, __pycache__/, .ipynb_checkpoints/, .pytest_cache/
├── patient_data.csv                # 100 anonymised outpatient records (18 columns), co-located with notebook
├── medicare_agent.ipynb            # FastAPI-backed submission notebook (18 cells: 9 Markdown, 9 code; 180 lines)
├── README.md                       # Project documentation, architecture, API usage, and verification guide
├── src/
│   ├── __init__.py                 # Package marker
│   ├── config.py                   # Typed Settings (BaseSettings), PROJECT_ROOT, PLACEHOLDER_API_KEYS, get_settings()
│   ├── schemas.py                  # Decoupled Pydantic v2 request, response, and error models
│   ├── data_loader.py              # Task 1: CSV loading, snake_case column normalization, EDA summary
│   ├── tools.py                    # Task 2: Clinical query tools, registry builder, Gemini TOOLS_SCHEMA
│   ├── agent.py                    # Tasks 3–5: SYSTEM_PROMPT, run_agent_with_metadata, run_agent, prompts
│   └── api/
│       ├── __init__.py             # Exports create_app and module-level app
│       ├── app.py                  # create_app(), lifespan initialization, ErrorResponse handler, app
│       ├── dependencies.py         # FastAPI Depends() providers (settings, DataFrame, tools, GenAI client)
│       └── routes/
│           ├── __init__.py         # Exports health_router and /api/v1 api_router
│           ├── health.py           # GET /health readiness endpoint
│           ├── patients.py         # GET /api/v1/eda, /patients, /patients/missed, /patients/{patient_id}
│           └── agent.py            # POST /api/v1/agent/analyze-patient, /missed-appointments, /query
└── tests/
    ├── __init__.py                 # Package marker
    ├── conftest.py                 # Shared pytest fixtures, synthetic settings, TestClient & mock factories
    ├── test_data_loader.py         # 4 tests for data loading, column normalization, errors, and EDA
    ├── test_tools.py               # 6 tests for tool behavior, JSON-native output, registry, and schema
    ├── test_agent.py               # 7 tests for agent loop, error/max_steps guards, and Task 4/5 flows
    ├── test_config.py              # 9 tests for Settings, placeholder key validation, schemas, and decoupling
    ├── test_api.py                 # 11 tests for FastAPI endpoints, DI, validation, 404/422/502/503, OpenAPI
    └── test_notebook.py            # 5 tests for <=250 lines, FastAPI endpoint/AST checks, secrets, .env.example, E2E run
```

*(Note: Create your local `.env` from `.env.example` during setup; `.env` is gitignored and never committed.)*

---

## 3. Dataset Specification (`patient_data.csv`)

`patient_data.csv` is co-located with `medicare_agent.ipynb` and contains **100** patient records across **18** columns (`(100, 18)`), with **0 missing values** across all columns:

| Column | Type | Description |
| :--- | :--- | :--- |
| `patient_id` | String | Unique patient identifier (e.g., `P0001`) |
| `patient_name` | String | Patient full name |
| `age` | Integer | Patient age in years |
| `gender` | String | `Male` / `Female` |
| `diagnosis` | String | Primary diagnosis (single or compound, e.g., `Type 2 Diabetes, CKD`) |
| `current_medication` | String | Current prescribed medication(s) |
| `lab_test` | String | Most recent lab test name (`HbA1c`, `BNP`, `FEV1%`, `eGFR`, `BP Systolic`, etc.) |
| `lab_value` | Float | Numerical result of the lab test |
| `lab_unit` | String | Unit of measurement (`%`, `pg/mL`, `mmHg`, `mL/min/1.73m²`, etc.) |
| `last_visit_date` | Date | Date of the last clinic visit |
| `next_scheduled_visit` | Date | Date of next scheduled appointment |
| `days_since_last_visit` | Integer | Days elapsed since the last visit |
| `missed_last_appointment` | String | `Yes` / `No` indicator for missed last appointment |
| `vitals_bp_systolic` | Integer | Systolic blood pressure (`mmHg`) |
| `vitals_bp_diastolic` | Integer | Diastolic blood pressure (`mmHg`) |
| `vitals_heart_rate` | Integer | Heart rate (beats per minute) |
| `vitals_spo2` | Integer | Blood oxygen saturation (`%`) |
| `notes` | String | Free-text clinical notes from the last visit |

### Key Dataset Characteristics
- **Column Normalization:** `load_data()` normalizes all headers via `df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)`.
- **Missed Appointments:** **15 of 100** patients have `missed_last_appointment == "Yes"` (`P0099` has the largest `days_since_last_visit` at `340` days among missed-appointment patients).
- **Diagnosis Distribution:** 15 distinct single and compound chronic condition groups across the 100 records (`Heart Failure`: 12, `Hypothyroidism`: 9, `Hypertension, Anemia`: 8, `COPD`: 7, `Osteoarthritis`: 7, `Type 2 Diabetes, Hypertension`: 7, `Depression`: 7, `Type 2 Diabetes`: 6, `COPD, Heart Failure`: 6, `Asthma`: 6, `Anemia`: 6, `Hypertension, Heart Failure`: 5, `Chronic Kidney Disease`: 5, `Hypertension`: 5, and `Type 2 Diabetes, CKD`: 4).

---

## 4. Module, FastAPI & Notebook Architecture

### Configuration & Schemas (`src/config.py`, `src/schemas.py`)
- **`src/config.py`:**
  - `PROJECT_ROOT: Path` resolves to the project root directory; `PLACEHOLDER_API_KEYS` defines `frozenset({"", "your_gemini_api_key_here", "your_api_key_here"})`.
  - `Settings(BaseSettings)` loads configuration from environment variables and `.env` (`env_file=(PROJECT_ROOT / ".env", ".env")`, case-insensitive, `extra="ignore"`):
    - `gemini_api_key: str = ""` (`GEMINI_API_KEY`)
    - `gemini_model: str = "gemini-3.8-flash"` (`GEMINI_MODEL`; blank/whitespace values fall back to `"gemini-3.8-flash"`)
    - `patient_data_path: str = "patient_data.csv"` (`PATIENT_DATA_PATH`; blank/whitespace values fall back to `"patient_data.csv"`)
    - `max_agent_steps: int = Field(default=10, ge=1, le=25)` (`MAX_AGENT_STEPS`; validates integer bounds `1..25` and rejects `bool`)
  - `Settings.is_api_key_configured` returns `True` only when `gemini_api_key.strip()` is non-empty and not in `PLACEHOLDER_API_KEYS` (case-insensitive).
  - `get_settings() -> Settings` returns a resolved `Settings` instance.
- **`src/schemas.py`:**
  - `NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]`
  - Shared `_AgentRequestBase` enforces `max_steps: int = Field(default=10, ge=1, le=25)` (rejecting `bool`) and optional `model: NonEmptyStr | None = None`.
  - Exported Pydantic v2 contracts: `HealthResponse`, `EDASummaryResponse`, `PatientRecord`, `PatientListResponse` (auto-populates `count = len(patients)` when `count` is omitted), `PatientAnalysisRequest`, `MissedAppointmentsRequest`, `AgentQueryRequest`, `AgentResponse`, and `ErrorResponse`.

### Core Clinical Modules (`src/data_loader.py`, `src/tools.py`, `src/agent.py`)
- **`src/data_loader.py` (Task 1):**
  - `load_data(filepath: str = "patient_data.csv") -> pd.DataFrame`: Checks file existence with `Path(filepath).is_file()` (raising `FileNotFoundError` otherwise), loads the CSV with `pandas.read_csv`, and normalizes headers to `snake_case`.
  - `get_eda_summary(df: pd.DataFrame) -> dict`: Computes a JSON-serializable summary with native Python types (`total_patients`, `missed_appointment_count`, `diagnosis_distribution`, `missing_values`).
- **`src/tools.py` (Task 2):**
  - Serializes outputs via `_native()` and `_df_to_records()` so `NaN`/`pd.NA` become `None` and NumPy scalars become native Python `int`/`float` values.
  - `get_patient_record(df: pd.DataFrame, patient_id: str) -> dict`: Case-insensitive, whitespace-trimmed lookup returning `{"error": "Patient <id> not found"}` when absent.
  - `get_missed_appointment_patients(df: pd.DataFrame, sort_by: str = "days_since_last_visit", descending: bool = True, limit: int | None = None) -> list[dict]`: Filters `"yes"` (case-insensitive), sorts with `na_position="last"`, and applies an optional `limit`.
  - `search_patients_by_diagnosis(df: pd.DataFrame, diagnosis: str = "", lab_test: str | None = None, min_lab_value: float | None = None, max_lab_value: float | None = None, min_bp_systolic: int | None = None, max_spo2: int | None = None, min_age: int | None = None) -> list[dict]`: Filters dynamically by case-insensitive substrings and optional numeric thresholds.
  - `build_tool_registry(df: pd.DataFrame) -> dict[str, Callable]`: Binds `df` into each tool function via `functools.partial`.
  - `TOOLS_SCHEMA`: `google.genai.types.Tool` object declaring all 3 `types.FunctionDeclaration` schemas.
- **`src/agent.py` (Tasks 3–5):**
  - `SYSTEM_PROMPT`: Instructs Gemini to query patient records **only** via tools and produce structured follow-up plans (`Risk Level`, `Key Clinical Findings`, `Recommended Actions`, `Timeline`).
  - `run_agent_with_metadata(user_prompt: str, client, tools_schema, tool_registry: dict, model: str | None = None, max_steps: int = 10) -> dict`: Resolves model (`model` → `os.getenv("GEMINI_MODEL")` → `"gemini-3.8-flash"`), runs up to `max_steps` turns via `client.models.generate_content(...)` + `_run_tool_call()`, handles unknown tools and runtime exceptions as `function_response` errors, and returns `{"response", "model_used", "steps_taken", "tools_called"}`.
  - `run_agent(...) -> str`: Preserves the string-returning interface by delegating to `run_agent_with_metadata(...)["response"]`.
  - `build_single_patient_prompt(patient_id: str = "P0001") -> str` and `MISSED_APPOINTMENTS_PROMPT`: Build Task 4 and Task 5 prompts.

### FastAPI REST API (`src/api/`)
- **App Factory & `lifespan` (`src/api/app.py`):**
  - `create_app(settings: Settings | None = None) -> FastAPI` builds the application (`title="MediCare Patient Follow-Up Agent API"`, `version="0.1.0"`), binds `settings` to `app.state.settings`, registers `_http_exception_handler` for `StarletteHTTPException`, and mounts `health_router` and `api_router` (`/api/v1`). Module-level `app = create_app()` is re-exported by `src/api/__init__.py`.
  - Async `lifespan` resolves `settings.patient_data_path` (falling back to `PROJECT_ROOT / path` via `_resolve_data_path` when a relative path is not in the working directory), loads `app.state.df` via `load_data(...)`, initializes `app.state.tool_registry` via `build_tool_registry(df)`, and instantiates `app.state.genai_client = genai.Client(...)` only when `settings.is_api_key_configured` is `True` (clearing `app.state.genai_client = None` on shutdown). Read-only health and patient endpoints remain operational even before a Gemini key is configured.
- **Dependency Injection (`src/api/dependencies.py`):**
  - `get_app_settings`, `get_dataframe`, `get_tool_registry`, and `get_genai_client` use FastAPI `Depends(...)` to read lifespan-initialized resources from `request.app.state`.
  - `get_genai_client` checks `settings.is_api_key_configured` and raises `503` if missing/placeholder; tests override it cleanly via `app.dependency_overrides[get_genai_client]`.
- **Synchronous Threadpool Execution & Route Order:**
  - All 8 route handlers in `src/api/routes/{health,patients,agent}.py` are synchronous `def` functions so FastAPI offloads blocking `pandas` and `google-genai` calls onto AnyIO's worker threadpool without blocking the ASGI event loop.
  - `GET /api/v1/patients/missed` is registered before `GET /api/v1/patients/{patient_id}` in `src/api/routes/patients.py` so `/patients/missed` is never captured as a `patient_id`.
- **Endpoint Reference (`/health` and `/api/v1/*`):**

| Method | Path | Request / Query Inputs | Response Model | Status Codes | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `GET` | `/health` | — | `HealthResponse` | `200` | Service status, `patient_count`, `model`, `api_key_configured` |
| `GET` | `/api/v1/eda` | — | `EDASummaryResponse` | `200` | Dataset counts, diagnosis distribution, missing values |
| `GET` | `/api/v1/patients` | `diagnosis`, `lab_test`, `min_lab_value`, `max_lab_value`, `min_bp_systolic` (`>=0`), `max_spo2` (`0..100`), `min_age` (`>=0`) | `PatientListResponse` | `200`, `422` | Pure-Python filtered search across patient records |
| `GET` | `/api/v1/patients/missed` | `sort_by` (default `days_since_last_visit`), `descending` (default `true`), `limit` (`>=0`) | `PatientListResponse` | `200`, `422` | List patients who missed their last appointment |
| `GET` | `/api/v1/patients/{patient_id}` | Path param `patient_id` (case-insensitive) | `PatientRecord` | `200`, `404`, `422` | Retrieve a single normalized patient record |
| `POST` | `/api/v1/agent/analyze-patient` | Body `PatientAnalysisRequest` (`patient_id`, optional `max_steps` `1..25`, `model`) | `AgentResponse` | `200`, `404`, `422`, `502`, `503` | Task 4 single-patient clinical analysis via Gemini |
| `POST` | `/api/v1/agent/missed-appointments` | Optional body `MissedAppointmentsRequest` (`max_steps` `1..25`, `model`) | `AgentResponse` | `200`, `422`, `502`, `503` | Task 5 missed-appointment follow-up prioritization |
| `POST` | `/api/v1/agent/query` | Body `AgentQueryRequest` (`prompt`, optional `max_steps` `1..25`, `model`) | `AgentResponse` | `200`, `422`, `502`, `503` | Ad-hoc clinical query executed by the agent |

- **HTTP Error Mapping & Secret Redaction:**
  - `404` (`ErrorResponse`, `error_code="NOT_FOUND"`): Unknown `patient_id` on `GET /api/v1/patients/{patient_id}` or `POST /api/v1/agent/analyze-patient` (checked before invoking Gemini).
  - `422` (FastAPI `HTTPValidationError`): Invalid query parameter bounds/types or invalid JSON payloads (blank/whitespace `patient_id` or `prompt`, `max_steps` outside `1..25` or boolean).
  - `502` (`ErrorResponse`, `error_code="UPSTREAM_LLM_ERROR"`): Upstream Gemini SDK exception during agent execution; `_sanitize_error_detail()` replaces any configured `GEMINI_API_KEY` occurrence with `[REDACTED]`.
  - `503` (`ErrorResponse`, `error_code="SERVICE_UNAVAILABLE"`): Missing or placeholder `GEMINI_API_KEY` when invoking `/api/v1/agent/*`, or uninitialized dataset/tool registry state.

### `medicare_agent.ipynb` (FastAPI-Backed Client Deliverable)
The notebook launches `uvicorn src.api.app:app` as a managed subprocess on a free `127.0.0.1` port and exercises the full workflow over `httpx` across **18 cells** (1 title Markdown cell, 8 Markdown cells, and 9 code cells) totaling **180 executable code lines** with zero `src/` imports:

| Section Heading | Cell | Executable Code Lines | Responsibility |
| :--- | :---: | :---: | :--- |
| `## Setup, Masked API Key & FastAPI Server` | Code 1 (Cell 2) | 54 | Imports (`httpx`, `load_dotenv`, stdlib), masked `GEMINI_API_KEY` check, co-located `patient_data.csv` assertion, `uvicorn src.api.app:app` subprocess with `atexit` `_stop_server()` cleanup, `httpx.Client(base_url=..., timeout=180.0, trust_env=False)`, `_api()` helper, and `/health` readiness polling |
| `## Task 1: Data Loading & Exploratory Analysis` | Code 2–4 (Cells 4–6) | 95 | `GET /api/v1/eda` + `GET /api/v1/patients` summary statistics and 4-figure Seaborn EDA suite (diagnosis burden & follow-up gaps, BP/SpO2 risk quadrant & clinical notes, 6 chronic biomarkers vs. clinical thresholds, age/gender cohort & correlation heatmap) |
| `## Task 2: Agent Tools & Patient Cohort Queries` | Code 5 (Cell 9) | 10 | `GET /openapi.json` path listing, `GET /api/v1/patients` (`diagnosis="Diabetes"`, `min_age=65`), and `GET /api/v1/patients/missed` (`limit=5`) |
| `## Task 3: Agentic Loop & Ad-Hoc Query` | Code 6 (Cell 11) | 16 | `_run_agent_endpoint()` helper and `POST /api/v1/agent/query` for an autonomous diabetic cohort follow-up plan |
| `## Task 4: Single Patient Analysis` | Code 7 (Cell 13) | 1 | `POST /api/v1/agent/analyze-patient` execution for patient `P0001` |
| `## Task 5: Missed Appointment Follow-Up` | Code 8 (Cell 15) | 1 | `POST /api/v1/agent/missed-appointments` execution (`{}`) for overdue follow-up prioritization |
| `## Server Shutdown` | Code 9 (Cell 17) | 3 | `client.close()`, `_stop_server()`, and clean `uvicorn` shutdown status (`server_proc.returncode`) |
| **Total** | **9 code cells** | **180** | **Well within the `<= 250` executable line constraint** |

---

## 5. Prerequisites & Setup with `uv`

- **Python:** `3.12` (pinned in `.python-version`, `requires-python = ">=3.12"` in `pyproject.toml`)
- **Package Manager:** [`uv`](https://docs.astral.sh/uv/)

1. Install runtime and development dependencies into the `uv`-managed virtual environment (note: `httpx>=0.29.0` is declared as a runtime dependency in `[project.dependencies]` of `pyproject.toml` because `medicare_agent.ipynb` calls the FastAPI endpoints over HTTP):
   ```bash
   uv sync
   ```
2. Create your local `.env` file from the committed template:
   ```bash
   cp .env.example .env
   ```
3. Edit `.env` and configure your Gemini key, model, and dataset path:
   ```env
   GEMINI_API_KEY=your_real_gemini_api_key
   GEMINI_MODEL=gemini-3.8-flash
   PATIENT_DATA_PATH=patient_data.csv
   ```
   *(Optional: set `MAX_AGENT_STEPS=10` (`1..25`) to configure the default API step limit. Any supported Gemini model ID such as `gemini-3.8-flash` or `gemini-4-hydrogen` can be set via `GEMINI_MODEL`.)*

---

## 6. Running the API Server & Notebook

### FastAPI REST Server (`uvicorn`)
Start the REST API server locally:
```bash
uv run uvicorn src.api.app:app --reload --host 127.0.0.1 --port 8000
```
*(Alternatively, launch via the app factory: `uv run uvicorn src.api.app:create_app --factory --host 127.0.0.1 --port 8000`.)*

Interactive API documentation is served at `http://127.0.0.1:8000/docs` (Swagger UI) and `http://127.0.0.1:8000/redoc`.

#### Example `curl` Requests
```bash
# 1. Health & readiness check (does not expose GEMINI_API_KEY)
curl -s http://127.0.0.1:8000/health

# 2. Dataset EDA summary
curl -s http://127.0.0.1:8000/api/v1/eda

# 3. Filter patients by diagnosis and clinical thresholds
curl -s "http://127.0.0.1:8000/api/v1/patients?diagnosis=Diabetes&min_age=65"

# 4. List top 5 overdue missed-appointment patients
curl -s "http://127.0.0.1:8000/api/v1/patients/missed?limit=5"

# 5. Retrieve a single patient record (case-insensitive ID)
curl -s http://127.0.0.1:8000/api/v1/patients/P0001

# 6. Run Task 4 autonomous analysis for a single patient (requires valid GEMINI_API_KEY)
curl -s -X POST http://127.0.0.1:8000/api/v1/agent/analyze-patient \
  -H "Content-Type: application/json" \
  -d '{"patient_id": "P0001"}'

# 7. Run Task 5 missed-appointment follow-up prioritization (requires valid GEMINI_API_KEY)
curl -s -X POST http://127.0.0.1:8000/api/v1/agent/missed-appointments \
  -H "Content-Type: application/json" \
  -d '{"max_steps": 10}'

# 8. Run an ad-hoc clinical agent query (requires valid GEMINI_API_KEY)
curl -s -X POST http://127.0.0.1:8000/api/v1/agent/query \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Identify high-risk diabetic patients requiring urgent follow-up.", "max_steps": 8}'
```

### FastAPI-Backed Notebook (`medicare_agent.ipynb`)
*(The notebook automatically starts a local `uvicorn src.api.app:app` server on a free `127.0.0.1` port, exercises `/health`, `/openapi.json`, and `/api/v1/*` via `httpx`, and shuts the server down cleanly at the end.)*

#### Interactive Mode (JupyterLab)
```bash
uv run jupyter lab medicare_agent.ipynb
```

#### Headless Execution (Execute & Save Cell Outputs In-Place)
```bash
uv run jupyter nbconvert --to notebook --execute medicare_agent.ipynb --output medicare_agent.ipynb
```

---

## 7. Testing & Verification

Run the full test suite or target specific test modules:

```bash
# Run all 6 test suites (42 tests)
uv run pytest tests/ -v

# Run configuration, schema, and FastAPI endpoint tests (20 tests)
uv run pytest tests/test_config.py tests/test_api.py -v

# Run only notebook constraint & execution checks (5 tests)
uv run pytest tests/test_notebook.py -v
```

### Test Suite Breakdown (42 Tests Total)

| Test File | Tests | Coverage |
| :--- | :---: | :--- |
| `tests/test_data_loader.py` | 4 | DataFrame shape (`100 x 18`), `snake_case` header normalization, `FileNotFoundError` handling, JSON-serializable EDA summary metrics (`15` missed appointments) |
| `tests/test_tools.py` | 6 | `get_patient_record` found/not-found behavior, `get_missed_appointment_patients` filtering/sorting/limit against `patient_data.csv`, `search_patients_by_diagnosis` multi-threshold filtering, `TOOLS_SCHEMA` validation, `build_tool_registry` binding |
| `tests/test_agent.py` | 7 | Direct text turn, single & multi-step tool calling, unknown/failing tool error recovery, `max_steps` termination guard, and Task 4 / Task 5 workflows with real CSV tools |
| `tests/test_config.py` | 9 | `Settings` defaults, `.env` and env var overrides, blank-value fallback, `max_agent_steps` (`1..25`, `bool` rejected), `is_api_key_configured` placeholder checks (6 cases), validation of all 9 Pydantic schemas, and AST import decoupling (`src/config.py`, `src/schemas.py`) |
| `tests/test_api.py` | 11 | `GET /health`, `GET /api/v1/eda`, `GET /api/v1/patients` filters & `422`, `GET /api/v1/patients/missed` sorting/limit/`422`, `GET /api/v1/patients/{patient_id}` `200`/`404`, all 3 `POST /api/v1/agent/*` routes (`200`/`404`/`422`/`502` key redaction/`503` unconfigured key), `lifespan` CSV path resolution, OpenAPI route registration, and `max_steps` guard |
| `tests/test_notebook.py` | 5 | `<= 250` executable line check, co-located `patient_data.csv` & FastAPI endpoint/AST checks (zero `src/` imports, no mock imports, `httpx`/`uvicorn`/`subprocess` usage, all 7 endpoints & 7 headings), regex scan for leaked API keys, `.env.example` / `.gitignore` verification, and end-to-end `nbconvert --execute` run |

### How Offline Mocking Works
- **`tests/test_agent.py`:** Replaces `client.models.generate_content` with `unittest.mock.MagicMock` returning `google.genai.types.GenerateContentResponse` objects, enabling deterministic millisecond-speed tests with no network calls (while Task 4 & 5 tests exercise the real `patient_data.csv` tool functions).
- **`tests/test_api.py` & `tests/conftest.py`:** Exercises the real FastAPI app via `fastapi.testclient.TestClient` (`api_client`, `agent_client_factory`) against real `patient_data.csv` tools, overriding `get_genai_client` with `MagicMock` (`make_text_response`, `make_tool_call_response`) and a synthetic test key (`SYNTHETIC_API_KEY`) for agent endpoints while testing `503` behavior against placeholder credentials (`unconfigured_settings`).
- **`tests/test_notebook.py` (`test_notebook_executes_end_to_end`):** Checks `GEMINI_API_KEY` from the shell environment or `.env`. If the key is absent or still a placeholder (`""`, `your_gemini_api_key_here`, `your_api_key_here`, case-insensitive), the test writes a temporary `sitecustomize.py` into `tmp_path/mock_site`, prepends it to `PYTHONPATH`, and sets `GEMINI_API_KEY="synthetic-notebook-mock-key-012345"` for the `nbconvert` subprocess. Because Python automatically imports `sitecustomize.py` in both the notebook kernel and its spawned `uvicorn` server process, `google.genai.Client` is mocked offline across Task 3 (`/api/v1/agent/query`), Task 4 (`/api/v1/agent/analyze-patient`), and Task 5 (`/api/v1/agent/missed-appointments`) using the real `patient_data.csv` tools without modifying any project files. The test also asserts expected output fragments (`100`, `15`, `Type 2 Diabetes`, tool names, `P0001`, `Aarav Sharma`, `P0099`, `Risk Level`, `Timeline`) and zero secret leaks (`synthetic-notebook-mock-key-012345`, `your_gemini_api_key_here`, `AIza`, or any active key). When a valid `GEMINI_API_KEY` is configured, it executes the notebook against the live Gemini API.

---

## 8. Security & Pre-Submission Checklist

- [ ] **No hardcoded secrets:** `medicare_agent.ipynb` loads `.env` via `load_dotenv()`, checks `os.getenv("GEMINI_API_KEY", "").strip()` against placeholder values without printing raw keys (`GEMINI_API_KEY=***MASKED***` or `NOT_CONFIGURED`), and API error responses sanitize any configured key before returning `502`. Run `uv run pytest tests/test_notebook.py -v` to verify `test_no_hardcoded_api_keys` passes on both source cells and saved cell outputs.
- [ ] **`.env` excluded from git/submission:** Confirm `.env` remains listed in `.gitignore` and is never packaged or committed; keep `.env.example` with placeholder values only (`GEMINI_API_KEY=your_gemini_api_key_here`, `GEMINI_MODEL=gemini-3.8-flash`, `PATIENT_DATA_PATH=patient_data.csv`).
- [ ] **Co-located dataset:** Confirm `patient_data.csv` sits in the exact same directory as `medicare_agent.ipynb`.
- [ ] **Live end-to-end execution & test verification:** Keep `medicare_agent.ipynb` executed top-to-bottom (`uv run jupyter nbconvert --to notebook --execute medicare_agent.ipynb --output medicare_agent.ipynb`) before submission so all Seaborn EDA figures and agent cell outputs are clearly visible with zero errors, confirm `medicare_agent.ipynb` stays `<= 250` executable lines (`180` currently), and run `uv run pytest tests/ -v` to confirm all 42 tests pass.
