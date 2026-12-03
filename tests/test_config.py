import pytest

from ai_lab.config import LabSettings, load_settings


def test_default_settings_have_no_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AI_LAB_API_KEY", raising=False)
    monkeypatch.delenv("AI_LAB_API_BASE_URL", raising=False)
    settings = LabSettings(_env_file=None)
    assert settings.api_key is None
    assert settings.api_base_url == "https://example.invalid"
    assert settings.max_retries == 2


def test_settings_load_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AI_LAB_API_BASE_URL", "https://mock.local")
    monkeypatch.setenv("AI_LAB_API_KEY", "test-only-placeholder")
    monkeypatch.setenv("AI_LAB_MAX_RETRIES", "3")
    monkeypatch.setenv("AI_LAB_REQUEST_TIMEOUT_SECONDS", "2.5")

    settings = load_settings()
    assert settings.api_base_url == "https://mock.local"
    assert settings.max_retries == 3
    assert settings.request_timeout_seconds == 2.5
    assert settings.api_key is not None
    assert settings.api_key.get_secret_value() == "test-only-placeholder"
    assert "test-only-placeholder" not in str(settings.api_key)
