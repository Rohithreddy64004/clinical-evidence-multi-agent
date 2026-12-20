import pytest


@pytest.fixture(autouse=True)
def disable_live_groq_for_tests(monkeypatch):
    """Prevent local .env credentials from enabling real provider calls in the suite."""

    monkeypatch.setenv("GROQ_ENABLED", "false")
    for variable in (
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "GROQ_TIMEOUT_SECONDS",
        "GROQ_MAX_RETRIES",
        "GEMINI_MODEL",
    ):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "")
