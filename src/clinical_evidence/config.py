"""Central application configuration."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-backed settings with safe defaults for local synthetic-only use."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    synthetic_only: bool = True
    pubmed_email: str | None = None
    pubmed_api_key: SecretStr | None = None
    pubmed_timeout_seconds: float = Field(default=30.0, gt=0)
    pubmed_max_retries: int = Field(default=3, ge=0, le=10)

    gmail_credentials_path: Path | None = None
    gmail_token_path: Path | None = None
    workflow_checkpoint_path: Path = Path("data/workflow_checkpoints.sqlite")
    delivery_ledger_path: Path = Path("data/delivery_audit.sqlite")

    embedding_model: str = "BAAI/bge-small-en-v1.5"

    groq_enabled: bool = True
    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"
    groq_timeout_seconds: float = Field(default=60.0, gt=0)
    groq_max_retries: int = Field(default=2, ge=0, le=10)
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-helium"

    opik_api_key: SecretStr | None = None
    opik_workspace: str | None = None
    opik_project_name: str = "clinical-evidence-intelligence"
    opik_enabled: bool = False


@lru_cache
def get_settings() -> Settings:
    """Return one cached settings instance."""

    return Settings()
