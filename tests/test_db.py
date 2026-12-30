"""Unit tests for SQLite persistence layer in `bugmemory.db`."""

from datetime import datetime, timezone
from pathlib import Path
import sqlite3

import pytest

from bugmemory.db import connect, count_comments, count_issues, get_issue, init_db, upsert_issues
from bugmemory.schemas import Comment, Issue


def _make_sample_issue(title: str = "Initial title", comment_body: str = "First reply") -> Issue:
    ts = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    return Issue(
        id=900,
        repo="tiangolo/sqlmodel",
        number=42,
        title=title,
        body="Bug description",
        state="closed",
        labels=["bug", "sqlalchemy"],
        author="alice",
        created_at=ts,
        updated_at=ts,
        closed_at=ts,
        url="https://github.com/tiangolo/sqlmodel/issues/42",
        comments_count=1,
        comments=[
            Comment(
                id=9001,
                issue_id=900,
                author="bob",
                body=comment_body,
                created_at=ts,
                updated_at=ts,
                url="https://github.com/tiangolo/sqlmodel/issues/42#issuecomment-9001",
            )
        ],
    )


def test_upsert_is_idempotent_and_updates_existing_rows(tmp_path: Path) -> None:
    conn = connect(tmp_path / "test.db")
    try:
        init_db(conn)

        issues_n, comments_n = upsert_issues(conn, [_make_sample_issue()])
        assert (issues_n, comments_n) == (1, 1)
        assert count_issues(conn) == 1
        assert count_comments(conn) == 1

        # Re-ingest updated version of the same issue/comment
        upsert_issues(
            conn,
            [_make_sample_issue(title="Updated title", comment_body="Edited reply")],
        )
        assert count_issues(conn) == 1
        assert count_comments(conn) == 1

        loaded = get_issue(conn, 900)
        assert loaded is not None
        assert loaded.title == "Updated title"
        assert loaded.labels == ["bug", "sqlalchemy"]
        assert len(loaded.comments) == 1
        assert loaded.comments[0].body == "Edited reply"
    finally:
        conn.close()


def test_foreign_key_constraint_is_enforced(tmp_path: Path) -> None:
    conn = connect(tmp_path / "fk.db")
    try:
        init_db(conn)
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO comments (
                    id, issue_id, author, body, created_at, updated_at, url, ingested_at
                ) VALUES (1, 999999, 'bob', 'orphan', '2026-01-01T00:00:00+00:00',
                          '2026-01-01T00:00:00+00:00', 'https://example.com', '2026-01-01T00:00:00+00:00')
                """
            )
    finally:
        conn.close()
