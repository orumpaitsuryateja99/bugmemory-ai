"""Offline unit tests for ChromaDB + BM25 index building."""

from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import chromadb

from bugmemory.db import connect, init_db, upsert_issues
from bugmemory.indexer import BM25Index, rebuild_indexes
from bugmemory.schemas import Issue


class FakeEmbedder:
    """Deterministic offline embedder producing 3-D vectors."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            vectors.append(
                [
                    1.0 if "session" in lower else 0.1,
                    1.0 if "migration" in lower else 0.1,
                    1.0 if "typing" in lower else 0.1,
                ]
            )
        return vectors


def _issue(issue_id: int, number: int, title: str, body: str) -> Issue:
    now = datetime(2025, 1, 1, tzinfo=timezone.utc)
    return Issue(
        id=issue_id,
        repo="fastapi/sqlmodel",
        number=number,
        title=title,
        body=body,
        state="closed",
        labels=["bug"],
        author="dev",
        created_at=now,
        updated_at=now,
        closed_at=now,
        url=f"https://github.com/fastapi/sqlmodel/issues/{number}",
        comments_count=0,
        comments=[],
    )


def test_rebuild_indexes_is_idempotent_and_persists_both_stores(tmp_path: Path) -> None:
    db_path = tmp_path / "bugmemory.db"
    chroma_path = tmp_path / "chroma"
    bm25_path = tmp_path / "bm25.json"

    conn = connect(db_path)
    init_db(conn)
    upsert_issues(
        conn,
        [
            _issue(1, 10, "Session leak", "Closing session fails during error handling."),
            _issue(2, 11, "Migration issue", "Alembic migration skips table rename."),
        ],
    )
    conn.close()

    embedder = FakeEmbedder()
    summary = rebuild_indexes(
        db_path=db_path,
        chroma_path=chroma_path,
        bm25_index_path=bm25_path,
        collection_name="test_chunks",
        embedder=embedder,
    )
    assert summary.issues_read == 2
    assert summary.chunks_created == 2
    assert bm25_path.exists()

    # Rebuild again after removing one issue to verify stale chunks are wiped.
    conn = connect(db_path)
    conn.execute("DELETE FROM issues WHERE id = 2")
    conn.commit()
    conn.close()

    summary2 = rebuild_indexes(
        db_path=db_path,
        chroma_path=chroma_path,
        bm25_index_path=bm25_path,
        collection_name="test_chunks",
        embedder=embedder,
    )
    assert summary2.issues_read == 1
    assert summary2.chunks_created == 1

    client = chromadb.PersistentClient(path=str(chroma_path))
    collection = client.get_collection("test_chunks")
    assert collection.count() == 1

    bm25 = BM25Index.load(bm25_path)
    assert len(bm25.chunks) == 1
    assert bm25.chunks[0].issue_id == 1
