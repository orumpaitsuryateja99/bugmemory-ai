"""Application configuration loaded from environment variables and `.env`."""

from pathlib import Path

from pydantic import Field, field_validator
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
        description="Legacy Gemini model name (superseded by llm_primary_model)",
    )
    llm_primary_model: str = Field(
        default="gemini/gemini-3.5-flash-lite",
        description="Primary LiteLLM model identifier (provider/model format)",
    )
    llm_fallback_models: list[str] = Field(
        default_factory=lambda: ["gemini/gemini-3.5-flash"],
        description="Ordered fallback LiteLLM model identifiers on 429/503/timeout",
    )
    llm_num_retries: int = Field(
        default=2,
        ge=0,
        description="Bounded retry count per deployment inside litellm.Router",
    )
    llm_timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        description="Per-request timeout in seconds for litellm.Router calls",
    )
    langfuse_public_key: str | None = Field(
        default=None,
        description="Optional Langfuse public key for tracing",
    )
    langfuse_secret_key: str | None = Field(
        default=None,
        description="Optional Langfuse secret key for tracing",
    )
    langfuse_host: str = Field(
        default="https://cloud.langfuse.com",
        description="Langfuse host URL",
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
    min_dense_similarity: float = Field(
        default=0.45,
        ge=-1.0,
        le=1.0,
        description="Minimum cosine similarity required before calling any LLM",
    )
    min_hybrid_score: float = Field(
        default=0.015,
        ge=0,
        description="Minimum top RRF score required before calling the LLM",
    )
    triage_data_dir: Path = Field(
        default=Path("data/triage"),
        description="Directory containing train/valid/test JSONL files for triage LoRA",
    )
    triage_adapter_path: Path = Field(
        default=Path("adapters/triage_lora"),
        description="Directory containing trained MLX LoRA adapter weights",
    )
    triage_base_model: str = Field(
        default="mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        description="Default MLX base model for local LoRA bug-triage fine-tuning",
    )
    mlflow_tracking_uri: str = Field(
        default="mlruns",
        description="Local MLflow tracking directory or URI for triage experiments",
    )
    mlflow_experiment_name: str = Field(
        default="bugmemory-triage",
        description="MLflow experiment name for triage fine-tuning runs",
    )

    @field_validator("llm_fallback_models", mode="before")
    @classmethod
    def _parse_fallback_models(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return []
            if not stripped.startswith("["):
                return [item.strip() for item in stripped.split(",") if item.strip()]
        return value
