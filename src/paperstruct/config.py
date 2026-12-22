"""Runtime configuration. All state is per-instance; nothing is loaded at import time."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from platformdirs import user_cache_dir, user_data_dir
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

AIProviderName = Literal[
    "ollama",
    "openai",
    "openrouter",
    "opencode",
    "openai_compatible",
    "anthropic",
]


def _default_data_dir() -> Path:
    return Path(user_data_dir("paperstruct", "paperstruct"))


def _default_cache_dir() -> Path:
    return Path(user_cache_dir("paperstruct", "paperstruct"))


class Settings(BaseSettings):
    """Configuration via ``PAPERSTRUCT_*`` environment variables or a local ``.env``."""

    model_config = SettingsConfigDict(
        env_prefix="PAPERSTRUCT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: Path = Field(default_factory=_default_data_dir)
    cache_dir: Path = Field(default_factory=_default_cache_dir)

    device: Literal["auto", "cpu", "cuda"] = "auto"
    layout_model_repo: str = "omnidoc/PP-DocLayoutV4"
    layout_model_file: str = "PP-DocLayoutV4.onnx"
    layout_model_sha256: str = "800db25f046af9395f7acde36c51a93fe2fce8019cfbb1bacb5a663d83a4c233"
    layout_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    page_batch_size: int = Field(default=4, ge=1, le=32)
    layout_dpi: int = Field(default=150, ge=72, le=300)
    ocr_dpi: int = Field(default=200, ge=100, le=300)
    onnx_threads: int = Field(default=0, ge=0, le=256)

    max_upload_mb: int | None = Field(default=None, ge=1, le=2048)
    max_pages: int | None = Field(default=None, ge=1, le=10000)
    sync_page_limit: int = Field(default=12, ge=0, le=1000)

    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = ""
    ollama_timeout: float = Field(default=180.0, ge=1.0, le=3600.0)

    ai_provider: AIProviderName = "ollama"
    ai_model: str = ""
    ai_base_url: str = ""
    ai_models_url: str = ""
    ai_api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    ai_timeout: float | None = Field(default=None, ge=1.0, le=3600.0)

    log_level: str = "INFO"
    web_dist: Path | None = None

    @field_validator("ollama_url")
    @classmethod
    def _clean_ollama_url(cls, value: str) -> str:
        return value.rstrip("/")

    @field_validator("ai_provider", mode="before")
    @classmethod
    def _normalize_provider(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        normalized = value.strip().lower().replace("-", "_")
        aliases = {
            "claude": "anthropic",
            "open_ai": "openai",
            "compatible": "openai_compatible",
            "custom": "openai_compatible",
            "local": "ollama",
        }
        return aliases.get(normalized, normalized)

    @field_validator("ai_base_url", "ai_models_url")
    @classmethod
    def _clean_ai_url(cls, value: str) -> str:
        return value.strip().rstrip("/")

    @field_validator("ai_model")
    @classmethod
    def _clean_ai_model(cls, value: str) -> str:
        return value.strip()

    @property
    def model_dir(self) -> Path:
        return self.cache_dir / "models"

    @property
    def layout_model_dir(self) -> Path:
        return self.model_dir / "pp-doclayout-v4"

    @property
    def layout_model_path(self) -> Path:
        return self.layout_model_dir / self.layout_model_file

    @property
    def db_path(self) -> Path:
        return self.data_dir / "paperstruct.sqlite3"

    @property
    def documents_dir(self) -> Path:
        return self.data_dir / "documents"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def tmp_dir(self) -> Path:
        return self.data_dir / "tmp"

    def ensure_directories(self) -> None:
        for directory in (
            self.data_dir,
            self.cache_dir,
            self.model_dir,
            self.documents_dir,
            self.jobs_dir,
            self.tmp_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
