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
    chroma_path: Path = Field(
        default=Path("data/chroma"),
        description="Path to the persistent local ChromaDB index directory",
    )
    chroma_collection: str = Field(
        default="bugmemory_chunks",
        description="ChromaDB collection name for indexed issue/comment chunks",
    )
    bm25_index_path: Path = Field(
        default=Path("data/bm25_index.json"),
        description="Path to the rebuildable BM25 keyword index JSON file",
    )
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="SentenceTransformers model name used for local embeddings",
    )
    gemini_api_key: str | None = Field(
        default=None,
        description="Google Gemini API key loaded from environment/.env",
    )
    gemini_model: str = Field(
        default="gemini-3.5-flash-lite",
        description="Gemini model used for structured bug investigation reports",
    )
    chunk_max_chars: int = Field(
        default=1200,
        gt=0,
        description="Maximum character length for each text chunk",
    )
    chunk_overlap_chars: int = Field(
        default=150,
        ge=0,
        description="Character overlap between consecutive chunks from the same text",
    )
    rrf_k: int = Field(
        default=60,
        gt=0,
        description="Reciprocal Rank Fusion smoothing constant k",
    )
    min_keyword_score: float = Field(
        default=0.5,
        ge=0,
        description="Minimum top BM25 score required before calling the LLM",
    )
    min_dense_score: float = Field(
        default=0.25,
        ge=-1.0,
        le=1.0,
        description="Minimum top cosine similarity required before calling the LLM",
    )
    min_hybrid_score: float = Field(
        default=0.015,
        ge=0,
        description="Minimum top RRF score required before calling the LLM",
    )
