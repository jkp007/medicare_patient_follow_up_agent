import ast
import json
import os
import re
import subprocess
from pathlib import Path

import nbformat
from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "medicare_agent.ipynb"
ENV_EXAMPLE_PATH = PROJECT_ROOT / ".env.example"
GITIGNORE_PATH = PROJECT_ROOT / ".gitignore"
DATA_PATH = PROJECT_ROOT / "patient_data.csv"

SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]*"),
    re.compile(r"(?<![A-Za-z0-9])sk-(?:proj-|ant-)?[A-Za-z0-9_\-]{12,}"),
    re.compile(r"(?<![A-Za-z0-9])xai-[A-Za-z0-9_\-]{10,}"),
    re.compile(r"(?<![A-Za-z0-9])ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}"),
)

SITECUSTOMIZE_MOCK = '''import google.genai as _genai
from google.genai import types as _types


def _text_resp(text: str) -> _types.GenerateContentResponse:
    return _types.GenerateContentResponse(
        candidates=[
            _types.Candidate(
                content=_types.Content(
                    role="model",
                    parts=[_types.Part.from_text(text=text)],
                )
            )
        ]
    )


def _call_resp(name: str, args: dict | None = None) -> _types.GenerateContentResponse:
    return _types.GenerateContentResponse(
        candidates=[
            _types.Candidate(
                content=_types.Content(
                    role="model",
                    parts=[_types.Part(function_call=_types.FunctionCall(name=name, args=args))],
                )
            )
        ]
    )


class _MockModels:
    def generate_content(self, *, model, contents, config=None):
        first_text = contents[0].parts[0].text or ""
        if "P0001" in first_text:
            if len(contents) == 1:
                return _call_resp("get_patient_record", {"patient_id": "P0001"})
            rec = contents[-1].parts[0].function_response.response
            return _text_resp(
                f"Risk Level: High\\n"
                f"Key Clinical Findings: {rec['patient_name']} ({rec['patient_id']}) - "
                f"{rec['diagnosis']}, {rec['lab_test']} {rec['lab_value']}{rec['lab_unit']}, "
                f"BP {rec['vitals_bp_systolic']}/{rec['vitals_bp_diastolic']} mmHg.\\n"
                f"Recommended Actions: Urgent glycemic and blood pressure review.\\n"
                f"Timeline: Within 48 hours."
            )
        if "missed" in first_text.lower():
            if len(contents) == 1:
                return _call_resp(
                    "get_missed_appointment_patients",
                    {"sort_by": "days_since_last_visit", "descending": True},
                )
            if len(contents) == 3:
                patients = contents[-1].parts[0].function_response.response["result"]
                return _call_resp("get_patient_record", {"patient_id": patients[0]["patient_id"]})
            missed = contents[2].parts[0].function_response.response["result"]
            top = contents[-1].parts[0].function_response.response
            return _text_resp(
                f"Prioritized Follow-Up Plan ({len(missed)} missed-appointment patients):\\n"
                f"1. {top['patient_id']} ({top['patient_name']}) - Risk Level: High | "
                f"Key Clinical Findings: {top['diagnosis']}, {top['lab_test']} "
                f"{top['lab_value']}{top['lab_unit']}, {top['days_since_last_visit']} days overdue | "
                f"Recommended Actions: Immediate phone outreach and clinic reschedule | "
                f"Timeline: Within 24-48 hours."
            )
        if len(contents) == 1:
            return _call_resp(
                "search_patients_by_diagnosis",
                {"diagnosis": "Diabetes", "min_age": 65},
            )
        matches = contents[-1].parts[0].function_response.response["result"]
        lead = matches[0]
        return _text_resp(
            f"Cohort Follow-Up Plan ({len(matches)} matching patients):\\n"
            f"1. {lead['patient_id']} ({lead['patient_name']}) - Risk Level: High | "
            f"Key Clinical Findings: {lead['diagnosis']}, {lead['lab_test']} "
            f"{lead['lab_value']}{lead['lab_unit']} | "
            f"Recommended Actions: Prioritize glycemic and vascular follow-up | "
            f"Timeline: Within 1 week."
        )


class _MockClient:
    def __init__(self, *args, **kwargs):
        self.models = _MockModels()


_genai.Client = _MockClient
'''


def _load_notebook():
    assert NOTEBOOK_PATH.is_file(), f"Notebook not found: {NOTEBOOK_PATH}"
    return nbformat.read(NOTEBOOK_PATH, as_version=4)


def _count_executable_code_lines(nb) -> int:
    count = 0
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        for line in cell.source.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                count += 1
    return count


def _cell_output_text(cell) -> str:
    chunks: list[str] = []
    for out in cell.get("outputs", []):
        if "text" in out:
            chunks.append(out["text"])
        if "data" in out and "text/plain" in out["data"]:
            chunks.append(out["data"]["text/plain"])
    return "\n".join(chunks)


def test_notebook_code_line_count() -> None:
    nb = _load_notebook()
    total_lines = _count_executable_code_lines(nb)
    assert 0 < total_lines <= 250, f"Expected 1..250 executable lines, got {total_lines}"


def test_notebook_uses_fastapi_endpoints() -> None:
    nb = _load_notebook()
    assert DATA_PATH.is_file(), f"Dataset missing next to notebook: {DATA_PATH}"

    code_cells = [c.source for c in nb.cells if c.cell_type == "code"]
    markdown_text = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    combined_code = "\n".join(code_cells)

    imported_modules: set[str] = set()
    used_names: set[str] = set()
    string_constants: set[str] = set()

    for src in code_cells:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_modules.add(alias.name)
                    assert alias.name != "src" and not alias.name.startswith("src.")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod:
                    imported_modules.add(mod)
                assert mod != "src" and not mod.startswith("src.")
            elif isinstance(node, ast.Name):
                used_names.add(node.id)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                string_constants.add(node.value)

    assert "patient_data.csv" in string_constants
    for forbidden in ("MagicMock", "unittest.mock", "sitecustomize"):
        assert forbidden not in combined_code

    assert "httpx" in imported_modules and "httpx" in used_names
    assert "seaborn" in imported_modules
    assert "uvicorn" in string_constants or "uvicorn" in imported_modules
    assert "subprocess" in imported_modules

    for endpoint in (
        "/health",
        "/api/v1/eda",
        "/api/v1/patients",
        "/api/v1/patients/missed",
        "/api/v1/agent/query",
        "/api/v1/agent/analyze-patient",
        "/api/v1/agent/missed-appointments",
    ):
        assert endpoint in combined_code, f"Missing expected endpoint in notebook: {endpoint}"

    for heading in ("Setup", "Task 1", "Task 2", "Task 3", "Task 4", "Task 5", "Server Shutdown"):
        assert heading in markdown_text, f"Missing expected Markdown heading: {heading}"


def test_no_hardcoded_api_keys() -> None:
    nb = _load_notebook()
    assert ENV_EXAMPLE_PATH.is_file()

    texts_to_scan = [ENV_EXAMPLE_PATH.read_text(encoding="utf-8")]
    for cell in nb.cells:
        texts_to_scan.append(cell.source)
        for output in cell.get("outputs", []):
            sanitized_out = dict(output)
            if isinstance(sanitized_out.get("data"), dict):
                sanitized_out["data"] = {
                    mime: val
                    for mime, val in sanitized_out["data"].items()
                    if not mime.startswith("image/")
                }
            texts_to_scan.append(json.dumps(sanitized_out))

    for text in texts_to_scan:
        for pattern in SECRET_PATTERNS:
            assert not pattern.search(text), f"Potential secret matched pattern {pattern.pattern}"


def test_env_example_exists_and_has_placeholders() -> None:
    assert ENV_EXAMPLE_PATH.is_file()
    assert GITIGNORE_PATH.is_file()

    env_vals = dotenv_values(ENV_EXAMPLE_PATH)
    assert env_vals.get("GEMINI_API_KEY") == "your_gemini_api_key_here"
    assert env_vals.get("GEMINI_MODEL") == "gemini-3.8-flash"

    ignored_entries = {line.strip() for line in GITIGNORE_PATH.read_text(encoding="utf-8").splitlines()}
    assert ".env" in ignored_entries


def test_notebook_executes_end_to_end(tmp_path: Path) -> None:
    assert NOTEBOOK_PATH.is_file()

    env_file_key = dotenv_values(PROJECT_ROOT / ".env").get("GEMINI_API_KEY") if (PROJECT_ROOT / ".env").is_file() else ""
    active_key = (os.getenv("GEMINI_API_KEY") or env_file_key or "").strip()
    has_real_key = bool(active_key) and active_key.casefold() not in {
        "",
        "your_gemini_api_key_here",
        "your_api_key_here",
    }

    env = os.environ.copy()
    for var, subdir in (
        ("JUPYTER_DATA_DIR", "jup_data"),
        ("JUPYTER_CONFIG_DIR", "jup_cfg"),
        ("JUPYTER_RUNTIME_DIR", "jup_run"),
        ("IPYTHONDIR", "ipython"),
    ):
        path = tmp_path / subdir
        path.mkdir(exist_ok=True)
        env[var] = str(path)

    if not has_real_key:
        mock_dir = tmp_path / "mock_site"
        mock_dir.mkdir()
        (mock_dir / "sitecustomize.py").write_text(SITECUSTOMIZE_MOCK, encoding="utf-8")
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{mock_dir}{os.pathsep}{existing_pp}" if existing_pp else str(mock_dir)
        env["GEMINI_API_KEY"] = "synthetic-notebook-mock-key-012345"

    out_path = tmp_path / "executed_medicare_agent.ipynb"
    proc = subprocess.run(
        [
            "uv",
            "run",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            str(NOTEBOOK_PATH),
            "--output-dir",
            str(tmp_path),
            "--output",
            out_path.name,
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, f"nbconvert failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert out_path.is_file()

    executed_nb = nbformat.read(out_path, as_version=4)
    code_cells = [c for c in executed_nb.cells if c.cell_type == "code"]
    assert code_cells
    for idx, cell in enumerate(code_cells):
        assert cell.execution_count is not None, f"Code cell {idx} did not execute"
        errors = [o for o in cell.get("outputs", []) if o.get("output_type") == "error"]
        assert not errors, f"Code cell {idx} raised error: {errors}"

    png_outputs = [
        o for c in code_cells for o in c.get("outputs", []) if "image/png" in o.get("data", {})
    ]
    assert len(png_outputs) >= 4, f"Expected >= 4 Seaborn PNG outputs, got {len(png_outputs)}"

    all_outputs = "\n".join(_cell_output_text(c) for c in code_cells)
    for expected in (
        "100",
        "15",
        "Type 2 Diabetes",
        "get_patient_record",
        "get_missed_appointment_patients",
        "search_patients_by_diagnosis",
        "P0001",
        "Aarav Sharma",
        "P0099",
        "Risk Level",
        "Timeline",
    ):
        assert expected in all_outputs, f"Missing expected output fragment: {expected}"

    if active_key:
        assert active_key not in all_outputs
    assert "synthetic-notebook-mock-key-012345" not in all_outputs
    assert "your_gemini_api_key_here" not in all_outputs
    assert "AIza" not in all_outputs
