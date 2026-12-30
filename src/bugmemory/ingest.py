"""CLI script to ingest closed GitHub issues and comments into SQLite."""

import argparse
import asyncio
from datetime import datetime, timezone
from pathlib import Path
import sys

import httpx

from bugmemory.config import Settings
from bugmemory.db import connect, init_db, upsert_issues
from bugmemory.github_client import GitHubAPIError, GitHubClient
from bugmemory.schemas import IngestSummary


async def run_ingest(
    *,
    repo: str,
    limit: int,
    db_path: Path,
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> IngestSummary:
    """Fetch closed issues from GitHub and upsert them into SQLite."""
    cfg = settings or Settings()
    started_at = datetime.now(timezone.utc)

    async with GitHubClient(
        token=cfg.github_token,
        api_base=cfg.github_api_base,
        timeout_seconds=cfg.request_timeout_seconds,
        max_retries=cfg.max_retries,
        max_rate_limit_wait_seconds=cfg.max_rate_limit_wait_seconds,
        transport=transport,
    ) as client:
        issues, prs_skipped = await client.fetch_closed_issues(repo=repo, limit=limit)

    comments_fetched = sum(len(issue.comments) for issue in issues)

    conn = connect(db_path)
    try:
        init_db(conn)
        issues_upserted, comments_upserted = upsert_issues(conn, issues)
    finally:
        conn.close()

    finished_at = datetime.now(timezone.utc)
    return IngestSummary(
        repo=repo,
        issues_fetched=len(issues),
        issues_upserted=issues_upserted,
        comments_fetched=comments_fetched,
        comments_upserted=comments_upserted,
        prs_skipped=prs_skipped,
        started_at=started_at,
        finished_at=finished_at,
    )


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def build_parser(settings: Settings) -> argparse.ArgumentParser:
    """Construct the CLI argument parser for `ingest.py`."""
    parser = argparse.ArgumentParser(
        prog="bugmemory-ingest",
        description="Fetch closed GitHub issues and comments into SQLite.",
    )
    parser.add_argument(
        "--repo",
        default=settings.github_repo,
        help="Public GitHub repository in owner/name format (default: %(default)s).",
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        default=50,
        help="Maximum number of closed non-PR issues to fetch (default: %(default)s).",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=settings.db_path,
        help="SQLite database file path (default: %(default)s).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for ingesting GitHub issues into SQLite."""
    settings = Settings()
    parser = build_parser(settings)
    args = parser.parse_args(argv)

    try:
        summary = asyncio.run(
            run_ingest(
                repo=args.repo,
                limit=args.limit,
                db_path=args.db_path,
                settings=settings,
            )
        )
    except GitHubAPIError as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        sys.exit(1)

    print(
        f"Ingested {summary.repo}: "
        f"{summary.issues_upserted} issues, {summary.comments_upserted} comments "
        f"(skipped {summary.prs_skipped} PRs) in {summary.duration_seconds:.2f}s "
        f"-> {args.db_path}"
    )


if __name__ == "__main__":
    main()
