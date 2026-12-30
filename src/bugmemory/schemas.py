"""Pydantic v2 schemas for GitHub issues, comments, and ingestion runs."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field


class Comment(BaseModel):
    """A single comment on a GitHub issue."""

    model_config = ConfigDict(extra="ignore")

    id: int
    issue_id: int
    author: str
    body: str
    created_at: datetime
    updated_at: datetime
    url: str

    @classmethod
    def from_github_payload(cls, payload: dict[str, Any], issue_id: int) -> "Comment":
        """Parse a raw GitHub REST API comment JSON object into a Comment."""
        user = payload.get("user") or {}
        return cls(
            id=payload["id"],
            issue_id=issue_id,
            author=user.get("login") or "ghost",
            body=payload.get("body") or "",
            created_at=payload["created_at"],
            updated_at=payload["updated_at"],
            url=payload["html_url"],
        )


class Issue(BaseModel):
    """A GitHub issue (excluding pull requests) and its associated comments."""

    model_config = ConfigDict(extra="ignore")

    id: int
    repo: str
    number: int
    title: str
    body: str = ""
    state: str
    labels: list[str] = Field(default_factory=list)
    author: str
    created_at: datetime
    updated_at: datetime
    closed_at: datetime | None = None
    url: str
    comments_count: int = Field(ge=0)
    comments: list[Comment] = Field(default_factory=list)

    @classmethod
    def from_github_payload(
        cls,
        payload: dict[str, Any],
        repo: str,
        comments: list[Comment] | None = None,
    ) -> "Issue":
        """Parse a raw GitHub REST API issue JSON object into an Issue."""
        user = payload.get("user") or {}
        raw_labels = payload.get("labels") or []
        labels = [
            label["name"] if isinstance(label, dict) else str(label)
            for label in raw_labels
        ]
        return cls(
            id=payload["id"],
            repo=repo,
            number=payload["number"],
            title=payload["title"],
            body=payload.get("body") or "",
            state=payload["state"],
            labels=labels,
            author=user.get("login") or "ghost",
            created_at=payload["created_at"],
            updated_at=payload["updated_at"],
            closed_at=payload.get("closed_at"),
            url=payload["html_url"],
            comments_count=payload.get("comments", 0),
            comments=comments if comments is not None else [],
        )


class IngestSummary(BaseModel):
    """Summary metrics produced by a single ingestion run."""

    repo: str
    issues_fetched: int = Field(ge=0)
    issues_upserted: int = Field(ge=0)
    comments_fetched: int = Field(ge=0)
    comments_upserted: int = Field(ge=0)
    prs_skipped: int = Field(default=0, ge=0)
    started_at: datetime
    finished_at: datetime

    @computed_field
    @property
    def duration_seconds(self) -> float:
        """Wall-clock duration of the ingestion run in seconds."""
        return max(0.0, (self.finished_at - self.started_at).total_seconds())


RetrievalMode = Literal["keyword", "dense", "hybrid"]


class Chunk(BaseModel):
    """A bounded text chunk derived from a GitHub issue or comment."""

    chunk_id: str
    issue_id: int
    issue_number: int
    source_type: Literal["issue", "comment"]
    comment_id: int | None = None
    url: str
    title: str
    text: str


class IndexSummary(BaseModel):
    """Summary metrics produced by rebuilding the local ChromaDB and BM25 indexes."""

    issues_read: int = Field(ge=0)
    chunks_created: int = Field(ge=0)
    chroma_path: str
    bm25_index_path: str
    duration_seconds: float = Field(ge=0)


class RetrievedChunk(BaseModel):
    """A chunk returned by keyword, dense, or hybrid retrieval with score metadata."""

    chunk: Chunk
    score: float
    mode: RetrievalMode
    keyword_rank: int | None = Field(default=None, ge=1)
    dense_rank: int | None = Field(default=None, ge=1)
    dense_similarity: float | None = Field(default=None)


class TokenUsage(BaseModel):
    """Token consumption reported by an LLM call."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class Citation(BaseModel):
    """A validated citation linking a claim back to a retrieved GitHub issue."""

    issue_id: int
    url: str
    chunk_id: str | None = None


class BugReportDraft(BaseModel):
    """Structured JSON output schema enforced for LLM generation."""

    summary: str
    likely_root_cause: str
    suggested_fix: str
    cited_issue_ids: list[int] = Field(default_factory=list)
    insufficient_evidence: bool = False


class LLMCallResult(BaseModel):
    """Structured LLM draft paired with routing, latency, token, and cost metadata."""

    draft: BugReportDraft
    model_used: str
    fallback_triggered: bool = False
    latency_ms: float = Field(ge=0.0)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    estimated_cost_usd: float | None = Field(default=None, ge=0.0)


class AnalyzeRequest(BaseModel):
    """Request payload for `POST /analyze`."""

    query: str = Field(min_length=1, description="Bug report or question to investigate")
    mode: RetrievalMode = Field(
        default="hybrid",
        description="Retrieval mode: keyword, dense, or hybrid",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of evidence chunks to retrieve",
    )


class AnalysisResponse(BaseModel):
    """Response payload returned by `POST /analyze`."""

    status: Literal["ok", "abstained"]
    mode: RetrievalMode
    query: str
    summary: str | None = None
    likely_root_cause: str | None = None
    suggested_fix: str | None = None
    cited_issue_ids: list[int] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    abstention_reason: str | None = None
    evidence: list[RetrievedChunk] = Field(default_factory=list)
    model_used: str | None = None
    fallback_triggered: bool = False
    latency_ms: float | None = Field(default=None, ge=0.0)
    token_usage: TokenUsage | None = None
    estimated_cost_usd: float | None = Field(default=None, ge=0.0)


class HealthResponse(BaseModel):
    """Response payload for `GET /health`."""

    status: str
    db_issues: int = Field(ge=0)
    chroma_ready: bool
    bm25_ready: bool


TriageCategory = Literal[
    "validation",
    "relationships",
    "migrations_schema",
    "queries_async",
    "typing_other",
]
TriageSeverity = Literal["high", "medium", "low"]


class TriagePrediction(BaseModel):
    """Structured triage label prediction for a GitHub issue."""

    category: TriageCategory
    severity: TriageSeverity


class TriageRequest(BaseModel):
    """Request payload for `POST /triage`."""

    title: str = Field(min_length=1, description="Issue title to classify")
    body: str = Field(default="", description="Optional issue body description")
    labels: list[str] = Field(
        default_factory=list,
        description="Optional GitHub labels attached to the issue",
    )


class TriageResponse(BaseModel):
    """Response payload returned by `POST /triage`."""

    category: TriageCategory
    severity: TriageSeverity
    model_used: str
    latency_ms: float = Field(ge=0.0)


class TriageEvalMetrics(BaseModel):
    """Evaluation metrics comparing zero-shot base vs. LoRA triage models."""

    macro_f1: float = Field(ge=0.0, le=1.0)
    category_macro_f1: float = Field(ge=0.0, le=1.0)
    severity_macro_f1: float = Field(ge=0.0, le=1.0)
    accuracy: float = Field(ge=0.0, le=1.0)
    valid_json_rate: float = Field(ge=0.0, le=1.0)
    p50_latency_ms: float = Field(ge=0.0)
    num_samples: int = Field(ge=0)
