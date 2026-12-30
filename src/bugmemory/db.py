"""SQLite persistence layer for GitHub issues and comments (source of truth)."""

from collections.abc import Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from bugmemory.schemas import Comment, Issue

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS issues (
    id INTEGER PRIMARY KEY,
    repo TEXT NOT NULL,
    number INTEGER NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    state TEXT NOT NULL,
    labels TEXT NOT NULL,
    author TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    closed_at TEXT,
    url TEXT NOT NULL,
    comments_count INTEGER NOT NULL,
    ingested_at TEXT NOT NULL,
    UNIQUE(repo, number)
);

CREATE TABLE IF NOT EXISTS comments (
    id INTEGER PRIMARY KEY,
    issue_id INTEGER NOT NULL,
    author TEXT NOT NULL,
    body TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    url TEXT NOT NULL,
    ingested_at TEXT NOT NULL,
    FOREIGN KEY (issue_id) REFERENCES issues(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_comments_issue_id ON comments(issue_id);
CREATE INDEX IF NOT EXISTS idx_issues_repo_closed_at ON issues(repo, closed_at);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys and WAL mode enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Create database tables and indexes if they do not already exist."""
    conn.executescript(SCHEMA_SQL)
    conn.commit()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def upsert_issues(conn: sqlite3.Connection, issues: Sequence[Issue]) -> tuple[int, int]:
    """Idempotently upsert issues and their nested comments in a single transaction.

    Returns:
        A tuple of `(issues_upserted, comments_upserted)`.
    """
    ingested_at = _utc_now_iso()
    issues_upserted = 0
    comments_upserted = 0

    with conn:
        for issue in issues:
            conn.execute(
                """
                INSERT INTO issues (
                    id, repo, number, title, body, state, labels, author,
                    created_at, updated_at, closed_at, url, comments_count, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    repo = excluded.repo,
                    number = excluded.number,
                    title = excluded.title,
                    body = excluded.body,
                    state = excluded.state,
                    labels = excluded.labels,
                    author = excluded.author,
                    created_at = excluded.created_at,
                    updated_at = excluded.updated_at,
                    closed_at = excluded.closed_at,
                    url = excluded.url,
                    comments_count = excluded.comments_count,
                    ingested_at = excluded.ingested_at
                """,
                (
                    issue.id,
                    issue.repo,
                    issue.number,
                    issue.title,
                    issue.body,
                    issue.state,
                    json.dumps(issue.labels),
                    issue.author,
                    issue.created_at.isoformat(),
                    issue.updated_at.isoformat(),
                    issue.closed_at.isoformat() if issue.closed_at else None,
                    issue.url,
                    issue.comments_count,
                    ingested_at,
                ),
            )
            issues_upserted += 1

            for comment in issue.comments:
                conn.execute(
                    """
                    INSERT INTO comments (
                        id, issue_id, author, body, created_at, updated_at, url, ingested_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        issue_id = excluded.issue_id,
                        author = excluded.author,
                        body = excluded.body,
                        created_at = excluded.created_at,
                        updated_at = excluded.updated_at,
                        url = excluded.url,
                        ingested_at = excluded.ingested_at
                    """,
                    (
                        comment.id,
                        issue.id,
                        comment.author,
                        comment.body,
                        comment.created_at.isoformat(),
                        comment.updated_at.isoformat(),
                        comment.url,
                        ingested_at,
                    ),
                )
                comments_upserted += 1

    return issues_upserted, comments_upserted


def count_issues(conn: sqlite3.Connection, repo: str | None = None) -> int:
    """Return total stored issues, optionally filtered by repository."""
    if repo is None:
        row = conn.execute("SELECT COUNT(*) FROM issues").fetchone()
    else:
        row = conn.execute("SELECT COUNT(*) FROM issues WHERE repo = ?", (repo,)).fetchone()
    return int(row[0])


def count_comments(conn: sqlite3.Connection, issue_id: int | None = None) -> int:
    """Return total stored comments, optionally filtered by issue ID."""
    if issue_id is None:
        row = conn.execute("SELECT COUNT(*) FROM comments").fetchone()
    else:
        row = conn.execute(
            "SELECT COUNT(*) FROM comments WHERE issue_id = ?", (issue_id,)
        ).fetchone()
    return int(row[0])


def get_issue(conn: sqlite3.Connection, issue_id: int) -> Issue | None:
    """Load a single Issue and its ordered comments from SQLite."""
    row = conn.execute("SELECT * FROM issues WHERE id = ?", (issue_id,)).fetchone()
    if row is None:
        return None

    comment_rows = conn.execute(
        "SELECT * FROM comments WHERE issue_id = ? ORDER BY created_at ASC, id ASC",
        (issue_id,),
    ).fetchall()
    comments = [
        Comment(
            id=c["id"],
            issue_id=c["issue_id"],
            author=c["author"],
            body=c["body"],
            created_at=c["created_at"],
            updated_at=c["updated_at"],
            url=c["url"],
        )
        for c in comment_rows
    ]

    return Issue(
        id=row["id"],
        repo=row["repo"],
        number=row["number"],
        title=row["title"],
        body=row["body"],
        state=row["state"],
        labels=json.loads(row["labels"]),
        author=row["author"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        closed_at=row["closed_at"],
        url=row["url"],
        comments_count=row["comments_count"],
        comments=comments,
    )


def list_issues(conn: sqlite3.Connection, repo: str | None = None) -> list[Issue]:
    """Load all stored issues with their ordered comments from SQLite."""
    if repo is None:
        issue_rows = conn.execute(
            "SELECT * FROM issues ORDER BY id ASC"
        ).fetchall()
    else:
        issue_rows = conn.execute(
            "SELECT * FROM issues WHERE repo = ? ORDER BY id ASC",
            (repo,),
        ).fetchall()

    if not issue_rows:
        return []

    issue_ids = [int(row["id"]) for row in issue_rows]
    comments_by_issue: dict[int, list[Comment]] = {issue_id: [] for issue_id in issue_ids}

    comment_rows = conn.execute(
        "SELECT * FROM comments ORDER BY issue_id ASC, created_at ASC, id ASC"
    ).fetchall()
    for c in comment_rows:
        issue_id = int(c["issue_id"])
        if issue_id not in comments_by_issue:
            continue
        comments_by_issue[issue_id].append(
            Comment(
                id=c["id"],
                issue_id=issue_id,
                author=c["author"],
                body=c["body"],
                created_at=c["created_at"],
                updated_at=c["updated_at"],
                url=c["url"],
            )
        )

    return [
        Issue(
            id=row["id"],
            repo=row["repo"],
            number=row["number"],
            title=row["title"],
            body=row["body"],
            state=row["state"],
            labels=json.loads(row["labels"]),
            author=row["author"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            closed_at=row["closed_at"],
            url=row["url"],
            comments_count=row["comments_count"],
            comments=comments_by_issue.get(int(row["id"]), []),
        )
        for row in issue_rows
    ]
