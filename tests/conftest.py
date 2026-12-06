from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from google.genai import types

from src.api.app import create_app
from src.api.dependencies import get_genai_client
from src.config import Settings
from src.data_loader import load_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_API_KEY = "synthetic-test-api-key-0123456789"


def make_text_response(text: str) -> types.GenerateContentResponse:
    """Build a Gemini GenerateContentResponse containing a text part."""
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=text)],
                )
            )
        ]
    )


def make_tool_call_response(calls: list[tuple[str, dict | None]]) -> types.GenerateContentResponse:
    """Build a Gemini GenerateContentResponse requesting one or more tool calls."""
    parts = [
        types.Part(function_call=types.FunctionCall(name=name, args=args))
        for name, args in calls
    ]
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts))]
    )


@pytest.fixture
def patient_df() -> pd.DataFrame:
    return load_data(str(PROJECT_ROOT / "patient_data.csv"))


@pytest.fixture
def unconfigured_settings() -> Settings:
    return Settings(
        _env_file=None,
        gemini_api_key="your_gemini_api_key_here",
        gemini_model="gemini-3.8-flash",
        patient_data_path=str(PROJECT_ROOT / "patient_data.csv"),
    )


@pytest.fixture
def configured_settings() -> Settings:
    return Settings(
        _env_file=None,
        gemini_api_key=SYNTHETIC_API_KEY,
        gemini_model="gemini-3.8-flash",
        patient_data_path=str(PROJECT_ROOT / "patient_data.csv"),
    )


@pytest.fixture
def api_client(unconfigured_settings: Settings) -> Generator[TestClient, None, None]:
    app = create_app(settings=unconfigured_settings)
    with TestClient(app) as client:
        yield client


@pytest.fixture
def agent_client_factory(configured_settings: Settings) -> Callable[[MagicMock], Generator[TestClient, None, None]]:
    """Context-manager factory yielding a TestClient with get_genai_client overridden."""

    @contextmanager
    def _create(mock_client: MagicMock) -> Generator[TestClient, None, None]:
        app = create_app(settings=configured_settings)
        app.dependency_overrides[get_genai_client] = lambda: mock_client
        try:
            with TestClient(app) as client:
                yield client
        finally:
            app.dependency_overrides.clear()

    return _create
