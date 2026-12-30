"""End-to-end offline tests for `bugmemory.ingest`."""

from pathlib import Path

import httpx

from bugmemory.config import Settings
from bugmemory.db import connect, count_comments, count_issues
from bugmemory.ingest import build_parser, run_ingest


def _mock_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/repos/tiangolo/sqlmodel/issues":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 10,
                        "number": 100,
                        "title": "Closed bug",
                        "body": "Details",
                        "state": "closed",
                        "labels": [{"name": "bug"}],
                        "user": {"login": "alice"},
                        "created_at": "2026-01-01T00:00:00Z",
                        "updated_at": "2026-01-02T00:00:00Z",
                        "closed_at": "2026-01-02T00:00:00Z",
                        "html_url": "https://github.com/tiangolo/sqlmodel/issues/100",
                        "comments": 1,
                    },
                    {
                        "id": 11,
                        "number": 101,
                        "title": "A PR",
                        "body": "",
                        "state": "closed",
                        "labels": [],
                        "user": {"login": "carol"},
                        "created_at": "2026-01-01T00:00:00Z",
                        "updated_at": "2026-01-02T00:00:00Z",
                        "closed_at": "2026-01-02T00:00:00Z",
                        "html_url": "https://github.com/tiangolo/sqlmodel/pull/101",
                        "comments": 0,
                        "pull_request": {},
                    },
                ],
            )
        if request.url.path == "/repos/tiangolo/sqlmodel/issues/100/comments":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 501,
                        "user": {"login": "bob"},
                        "body": "Fix merged",
                        "created_at": "2026-01-02T00:00:00Z",
                        "updated_at": "2026-01-02T00:00:00Z",
                        "html_url": "https://github.com/tiangolo/sqlmodel/issues/100#issuecomment-501",
                    }
                ],
            )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


async def test_run_ingest_is_idempotent_across_reruns(tmp_path: Path) -> None:
    db_path = tmp_path / "bugmemory.db"
    settings = Settings(github_token=None, db_path=db_path)

    first = await run_ingest(
        repo="tiangolo/sqlmodel",
        limit=10,
        db_path=db_path,
        settings=settings,
        transport=_mock_transport(),
    )
    second = await run_ingest(
        repo="tiangolo/sqlmodel",
        limit=10,
        db_path=db_path,
        settings=settings,
        transport=_mock_transport(),
    )

    assert first.issues_fetched == 1
    assert first.comments_fetched == 1
    assert first.prs_skipped == 1
    assert second.issues_upserted == 1
    assert second.comments_upserted == 1

    conn = connect(db_path)
    try:
        assert count_issues(conn, "tiangolo/sqlmodel") == 1
        assert count_comments(conn) == 1
    finally:
        conn.close()


def test_build_parser_defaults() -> None:
    settings = Settings(github_repo="tiangolo/sqlmodel", db_path=Path("data/test.db"))
    args = build_parser(settings).parse_args([])

    assert args.repo == "tiangolo/sqlmodel"
    assert args.limit == 50
    assert args.db_path == Path("data/test.db")
