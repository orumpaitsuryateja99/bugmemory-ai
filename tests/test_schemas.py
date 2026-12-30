"""Unit tests for Pydantic v2 models in `bugmemory.schemas`."""

from datetime import datetime, timezone

from bugmemory.schemas import Comment, IngestSummary, Issue


def test_comment_from_github_payload_handles_nulls() -> None:
    payload = {
        "id": 101,
        "user": None,
        "body": None,
        "created_at": "2026-01-01T12:00:00Z",
        "updated_at": "2026-01-01T12:30:00Z",
        "html_url": "https://github.com/tiangolo/sqlmodel/issues/1#issuecomment-101",
    }
    comment = Comment.from_github_payload(payload, issue_id=50)

    assert comment.id == 101
    assert comment.issue_id == 50
    assert comment.author == "ghost"
    assert comment.body == ""
    assert comment.created_at == datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def test_issue_from_github_payload_extracts_labels_and_defaults() -> None:
    payload = {
        "id": 500,
        "number": 42,
        "title": "Session flush issue",
        "body": None,
        "state": "closed",
        "labels": [{"name": "bug"}, {"name": "orm"}],
        "user": None,
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-02T00:00:00Z",
        "closed_at": "2026-01-02T00:00:00Z",
        "html_url": "https://github.com/tiangolo/sqlmodel/issues/42",
        "comments": 2,
    }
    issue = Issue.from_github_payload(payload, repo="tiangolo/sqlmodel")

    assert issue.id == 500
    assert issue.repo == "tiangolo/sqlmodel"
    assert issue.number == 42
    assert issue.body == ""
    assert issue.author == "ghost"
    assert issue.labels == ["bug", "orm"]
    assert issue.comments_count == 2
    assert issue.comments == []


def test_ingest_summary_computes_duration() -> None:
    start = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    end = datetime(2026, 1, 1, 12, 0, 3, 500_000, tzinfo=timezone.utc)
    summary = IngestSummary(
        repo="tiangolo/sqlmodel",
        issues_fetched=10,
        issues_upserted=10,
        comments_fetched=5,
        comments_upserted=5,
        prs_skipped=2,
        started_at=start,
        finished_at=end,
    )

    assert summary.duration_seconds == 3.5
