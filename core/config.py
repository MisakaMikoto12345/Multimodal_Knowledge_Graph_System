"""Global configuration using Pydantic Settings, loaded from .env."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM ---
    openai_api_key: str = Field(default="")
    openai_base_url: str | None = Field(default=None)
    llm_model: str = Field(default="gpt-4.1-mini")
    llm_small_model: str = Field(default="gpt-4.1-nano")

    # --- Embedding ---
    embedding_model: str = Field(default="text-embedding-3-small")

    # --- Neo4j ---
    neo4j_uri: str = Field(default="bolt://localhost:7687")
    neo4j_user: str = Field(default="neo4j")
    neo4j_password: str = Field(default="password")

    # --- Web Crawling ---
    tavily_api_key: str | None = Field(default=None)

    # --- Application ---
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    streamlit_port: int = Field(default=8501)
    upload_dir: str = Field(default="./uploads")
    max_upload_size_mb: int = Field(default=100)

    @property
    def upload_path(self) -> Path:
        p = Path(self.upload_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
