"""Application configuration loaded from environment variables and `.env`."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for BugMemory AI ingestion and storage."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    github_token: str | None = Field(default=None, description="Optional GitHub PAT")
    github_repo: str = Field(
        default="fastapi/sqlmodel",
        description="Public GitHub repository in owner/name format",
    )
    db_path: Path = Field(
        default=Path("data/bugmemory.db"),
        description="Path to the SQLite database file",
    )
    github_api_base: str = Field(
        default="https://api.github.com",
        description="Base URL for the GitHub REST API",
    )
    request_timeout_seconds: float = Field(
        default=15.0,
        gt=0,
        description="HTTP request timeout in seconds",
    )
    max_retries: int = Field(
        default=3,
        ge=0,
        description="Maximum retries for transient errors and timeouts",
    )
    max_rate_limit_wait_seconds: float = Field(
        default=60.0,
        ge=0,
        description="Maximum seconds to sleep automatically on 403/429 rate limits",
    )
