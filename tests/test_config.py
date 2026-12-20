import pytest

from clinical_evidence.config import Settings
from clinical_evidence.logging_config import configure_logging


def test_synthetic_only_defaults(monkeypatch):
    monkeypatch.delenv("SYNTHETIC_ONLY", raising=False)
    monkeypatch.delenv("GROQ_ENABLED", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = Settings(_env_file=None)
    assert settings.synthetic_only is True
    assert settings.pubmed_api_key is None
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.groq_enabled is True
    assert settings.groq_api_key is None
    assert settings.groq_model == "openai/gpt-oss-120b"
    assert settings.groq_timeout_seconds == 60
    assert settings.groq_max_retries == 2
    assert settings.gemini_api_key is None
    assert settings.gemini_model == "gemini-helium"
    assert settings.opik_enabled is False


def test_environment_overrides(monkeypatch):
    monkeypatch.setenv("SYNTHETIC_ONLY", "false")
    monkeypatch.setenv("PUBMED_TIMEOUT_SECONDS", "12")
    monkeypatch.setenv("GROQ_ENABLED", "true")
    monkeypatch.setenv("GROQ_API_KEY", "test-secret")
    monkeypatch.setenv("GROQ_MODEL", "test-model")
    monkeypatch.setenv("GROQ_TIMEOUT_SECONDS", "7")
    monkeypatch.setenv("GROQ_MAX_RETRIES", "1")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-secret")
    monkeypatch.setenv("GEMINI_MODEL", "test-gemini-model")
    monkeypatch.setenv("EMBEDDING_MODEL", "test-embedding-model")
    monkeypatch.setenv("OPIK_ENABLED", "true")
    settings = Settings(_env_file=None)
    assert settings.synthetic_only is False
    assert settings.pubmed_timeout_seconds == 12
    assert settings.embedding_model == "test-embedding-model"
    assert settings.groq_enabled is True
    assert settings.groq_api_key.get_secret_value() == "test-secret"
    assert settings.groq_model == "test-model"
    assert settings.groq_timeout_seconds == 7
    assert settings.groq_max_retries == 1
    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == "test-gemini-secret"
    assert settings.gemini_model == "test-gemini-model"
    assert settings.opik_enabled is True


def test_invalid_timeout_is_rejected():
    with pytest.raises(Exception) as error:
        Settings(_env_file=None, groq_timeout_seconds=0)
    assert "greater than 0" in str(error.value)


def test_logging_configures_without_secrets(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-secret")
    configure_logging("INFO")
    settings = Settings(_env_file=None)
    assert settings.groq_api_key is not None
    assert settings.groq_api_key.get_secret_value() == "test-secret"


def test_invalid_groq_retry_limit_is_rejected():
    with pytest.raises(Exception):
        Settings(_env_file=None, groq_max_retries=11)
