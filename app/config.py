"""Application settings loaded from environment variables."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for database, Whisper STT, and server."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "VoxScribe Multilingual STT"
    database_url: str = "sqlite:///./transcriptions.db"
    whisper_model_size: str = "base"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    whisper_cpu_threads: int = 2
    whisper_beam_size: int = 1
    groq_api_key: str = ""
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: str = "*"

    @property
    def normalized_database_url(self) -> str:
        """Normalize legacy postgres:// URLs for SQLAlchemy 2.0 compatibility."""
        url = self.database_url.strip()
        if url.startswith("postgres://"):
            return url.replace("postgres://", "postgresql://", 1)
        return url


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
