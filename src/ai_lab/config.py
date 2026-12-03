from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class LabSettings(BaseSettings):
    """Environment-driven settings for the AI01 lab without hardcoded secrets."""

    model_config = SettingsConfigDict(
        env_prefix="AI_LAB_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    api_base_url: str = "https://example.invalid"
    api_key: SecretStr | None = None
    request_timeout_seconds: float = Field(default=5.0, gt=0)
    max_retries: int = Field(default=2, ge=0, le=5)
    retry_backoff_seconds: float = Field(default=0.1, ge=0)


def load_settings() -> LabSettings:
    """Load lab settings from environment variables and optional .env file."""
    return LabSettings()
