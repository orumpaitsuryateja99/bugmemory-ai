"""Unit tests for SQLite issue/comment chunking."""

from datetime import datetime, timezone
from pathlib import Path

import pytest

from bugmemory.chunker import (
    build_chunks_from_db,
    chunk_issue,
    is_low_signal_comment,
    normalize_text,
    split_text,
)
from bugmemory.db import connect, init_db, upsert_issues
from bugmemory.schemas import Comment, Issue


def _make_issue(
    issue_id: int = 101,
    number: int = 12,
    body: str = "Short bug report body.",
    comments: list[Comment] | None = None,
) -> Issue:
    now = datetime(2025, 1, 1, tzinfo=timezone.utc)
    return Issue(
        id=issue_id,
        repo="fastapi/sqlmodel",
        number=number,
        title="SQLModel session refresh fails",
        body=body,
        state="closed",
        labels=["bug"],
        author="alice",
        created_at=now,
        updated_at=now,
        closed_at=now,
        url=f"https://github.com/fastapi/sqlmodel/issues/{number}",
        comments_count=len(comments or []),
        comments=comments or [],
    )


def _make_comment(comment_id: int, issue_id: int, body: str) -> Comment:
    now = datetime(2025, 1, 2, tzinfo=timezone.utc)
    return Comment(
        id=comment_id,
        issue_id=issue_id,
        author="bob",
        body=body,
        created_at=now,
        updated_at=now,
        url=f"https://github.com/fastapi/sqlmodel/issues/12#issuecomment-{comment_id}",
    )


def test_normalize_text_collapses_blank_lines_and_strips_nulls() -> None:
    raw = "line 1\r\n\r\n\r\n\r\nline 2\x00\n"
    assert normalize_text(raw) == "line 1\n\nline 2"


def test_split_text_respects_max_chars_and_overlap() -> None:
    text = "\n\n".join(f"Paragraph {i} " + ("word " * 15) for i in range(6))
    pieces = split_text(text, max_chars=220, overlap_chars=40)
    assert len(pieces) >= 3
    assert all(len(p) <= 220 for p in pieces)
    assert all(p.strip() == p for p in pieces)


def test_split_text_validates_arguments() -> None:
    with pytest.raises(ValueError):
        split_text("hello", max_chars=0, overlap_chars=0)
    with pytest.raises(ValueError):
        split_text("hello", max_chars=10, overlap_chars=10)


def test_chunk_issue_preserves_metadata_and_skips_empty_comments() -> None:
    comment_ok = _make_comment(501, 101, "Confirmed fixed by calling session.commit() first.")
    comment_empty = _make_comment(502, 101, "   \n\t  ")
    issue = _make_issue(comments=[comment_ok, comment_empty])

    chunks = chunk_issue(issue, max_chars=500, overlap_chars=50)
    assert len(chunks) == 2

    issue_chunk, comment_chunk = chunks
    assert issue_chunk.chunk_id == "issue-101-0"
    assert issue_chunk.issue_id == 101
    assert issue_chunk.source_type == "issue"
    assert issue_chunk.comment_id is None
    assert issue_chunk.url == issue.url
    assert "[Issue #12]" in issue_chunk.text

    assert comment_chunk.chunk_id == "comment-501-0"
    assert comment_chunk.issue_id == 101
    assert comment_chunk.source_type == "comment"
    assert comment_chunk.comment_id == 501
    assert comment_chunk.url == comment_ok.url
    assert "comment by @bob" in comment_chunk.text


def test_build_chunks_from_db_splits_long_issue_body(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    conn = connect(db_path)
    init_db(conn)
    long_body = "\n\n".join(f"Section {i}: " + ("detail " * 30) for i in range(5))
    upsert_issues(conn, [_make_issue(body=long_body)])
    conn.close()

    issues_read, chunks = build_chunks_from_db(db_path, max_chars=300, overlap_chars=40)
    assert issues_read == 1
    assert len(chunks) >= 3
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(c.issue_id == 101 for c in chunks)


def test_is_low_signal_comment_filters_noise_and_keeps_technical_content() -> None:
    # Low-signal noise should be dropped.
    assert is_low_signal_comment("") is True
    assert is_low_signal_comment("   \n\t ") is True
    assert is_low_signal_comment("+1") is True
    assert is_low_signal_comment("same here!") is True
    assert is_low_signal_comment("Any update on this?") is True
    assert is_low_signal_comment("bump") is True
    assert is_low_signal_comment("Thanks a lot!") is True
    assert is_low_signal_comment("I need this too please") is True

    # Medium 30-80 char noise phrases without technical signals should be dropped.
    assert is_low_signal_comment("I am also facing the same issue in my project right now.") is True
    assert is_low_signal_comment("Any updates on this? Would really appreciate a reply soon!") is True
    assert is_low_signal_comment("Are there any workarounds available for this yet?") is True
    assert is_low_signal_comment("+1 really hoping this gets prioritized soon please") is True

    # Short/medium comments with code or technical signals should be preserved.
    assert is_low_signal_comment("Any workaround for `expire_on_commit=False`?") is False
    assert is_low_signal_comment("Use `expire_on_commit=False`") is False
    assert is_low_signal_comment("Fixed in #412") is False
    assert is_low_signal_comment("KeyError on session.get()") is False
    assert is_low_signal_comment("Confirmed fixed by calling session.commit() first.") is False


def test_chunk_issue_drops_low_signal_comments() -> None:
    comments = [
        _make_comment(1, 101, "+1"),
        _make_comment(2, 101, "Any update on this?"),
        _make_comment(3, 101, "Use `session.expire_on_commit = False`"),
        _make_comment(4, 101, "This happens when the relationship lazy-loads after commit."),
    ]
    issue = _make_issue(comments=comments)
    chunks = chunk_issue(issue, max_chars=500, overlap_chars=50)
    comment_ids = [c.comment_id for c in chunks if c.source_type == "comment"]
    assert comment_ids == [3, 4]
