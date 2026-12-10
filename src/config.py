from pathlib import Path

from pydantic import Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve relative to medicare-followup-agent/ so .env discovery works regardless of cwd.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Template values from .env.example that should still count as "unconfigured".
PLACEHOLDER_API_KEYS = frozenset({"", "your_gemini_api_key_here", "your_api_key_here"})


class Settings(BaseSettings):
    """Typed application settings resolved from environment variables and .env."""

    model_config = SettingsConfigDict(
        # Prefer the project-root .env, falling back to a .env in the current working directory.
        env_file=(PROJECT_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # Ignore unrelated environment variables without failing startup.
    )

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    gemini_timeout_seconds: float = Field(default=45.0, gt=0.0, le=300.0)
    patient_data_path: str = "patient_data.csv"
    max_agent_steps: int = Field(default=10, ge=1, le=25)

    @field_validator("gemini_model", "patient_data_path", mode="before")
    @classmethod
    def _default_if_blank(cls, value: object, info: ValidationInfo) -> object:
        # Blank env vars (e.g. GEMINI_MODEL="") would otherwise override non-empty defaults.
        if isinstance(value, str):
            stripped = value.strip()
            return stripped if stripped else cls.model_fields[info.field_name].default
        return value

    @field_validator("max_agent_steps", "gemini_timeout_seconds", mode="before")
    @classmethod
    def _reject_bool_numbers(cls, value: object, info: ValidationInfo) -> object:
        # In Python bool subclasses int, so Pydantic would otherwise coerce True/False to 1/0.
        if isinstance(value, bool):
            raise ValueError(f"{info.field_name} must be numeric, not bool")
        return value

    @property
    def is_api_key_configured(self) -> bool:
        """Return True when GEMINI_API_KEY is set to a non-placeholder value."""
        key = self.gemini_api_key.strip()
        return bool(key) and key.casefold() not in PLACEHOLDER_API_KEYS


def get_settings() -> Settings:
    """Create and return a resolved Settings instance."""
    return Settings()
