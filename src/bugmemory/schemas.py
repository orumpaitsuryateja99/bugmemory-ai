"""Pydantic v2 schemas for GitHub issues, comments, and ingestion runs."""

from datetime import datetime
from typing import Any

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
