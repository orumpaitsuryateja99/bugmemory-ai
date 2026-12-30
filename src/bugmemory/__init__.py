"""BugMemory AI — GitHub issue ingestion and SQLite storage layer."""

from bugmemory.schemas import Comment, IngestSummary, Issue

__all__ = ["Comment", "IngestSummary", "Issue", "main"]


def main() -> None:
    """Default package CLI entrypoint."""
    print("BugMemory AI — run `bugmemory-ingest` to ingest GitHub issues.")
