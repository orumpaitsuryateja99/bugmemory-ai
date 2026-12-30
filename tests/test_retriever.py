"""Offline unit tests for BM25, ChromaDB dense, and RRF hybrid retrieval."""

from collections.abc import Sequence
from pathlib import Path

import chromadb
import pytest

from bugmemory.indexer import BM25Index, rebuild_chroma_index
from bugmemory.retriever import HybridRetriever, reciprocal_rank_fusion
from bugmemory.schemas import Chunk, RetrievedChunk


class StubEmbedder:
    """Offline embedder encoding domain keywords into orthogonal axes."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            vectors.append(
                [
                    1.0 if ("session" in lower or "connection" in lower) else 0.0,
                    1.0 if ("alembic" in lower or "migration" in lower) else 0.0,
                    1.0 if ("pydantic" in lower or "validation" in lower) else 0.0,
                ]
            )
        return vectors


def _chunk(cid: str, issue_id: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=cid,
        issue_id=issue_id,
        issue_number=issue_id,
        source_type="issue",
        comment_id=None,
        url=f"https://github.com/fastapi/sqlmodel/issues/{issue_id}",
        title=f"Issue {issue_id}",
        text=text,
    )


def test_reciprocal_rank_fusion_exact_scores_and_ranks() -> None:
    c1 = _chunk("c1", 1, "one")
    c2 = _chunk("c2", 2, "two")
    c3 = _chunk("c3", 3, "three")

    keyword_list = [
        RetrievedChunk(chunk=c1, score=5.0, mode="keyword", keyword_rank=1),
        RetrievedChunk(chunk=c2, score=3.0, mode="keyword", keyword_rank=2),
    ]
    dense_list = [
        RetrievedChunk(chunk=c2, score=0.9, mode="dense", dense_rank=1),
        RetrievedChunk(chunk=c3, score=0.7, mode="dense", dense_rank=2),
    ]

    fused = reciprocal_rank_fusion([keyword_list, dense_list], k=60, top_k=5)
    assert [r.chunk.chunk_id for r in fused] == ["c2", "c1", "c3"]

    expected_c2 = (1 / 62) + (1 / 61)
    expected_c1 = 1 / 61
    expected_c3 = 1 / 62
    assert fused[0].score == pytest.approx(expected_c2)
    assert fused[0].keyword_rank == 2
    assert fused[0].dense_rank == 1
    assert fused[0].dense_similarity == pytest.approx(0.9)
    assert fused[1].score == pytest.approx(expected_c1)
    assert fused[1].keyword_rank == 1
    assert fused[1].dense_rank is None
    assert fused[1].dense_similarity is None
    assert fused[2].score == pytest.approx(expected_c3)
    assert fused[2].dense_rank == 2
    assert fused[2].dense_similarity == pytest.approx(0.7)


def test_hybrid_retriever_supports_all_three_modes(tmp_path: Path) -> None:
    chunks = [
        _chunk("issue-1-0", 1, "SQLAlchemy session timeout and connection pool leak."),
        _chunk("issue-2-0", 2, "Alembic migration fails on nullable column."),
        _chunk("issue-3-0", 3, "Pydantic validation error for Optional datetime."),
    ]
    embedder = StubEmbedder()
    chroma_path = tmp_path / "chroma"
    rebuild_chroma_index(
        chunks,
        chroma_path=chroma_path,
        collection_name="ret_test",
        embedder=embedder,
    )
    client = chromadb.PersistentClient(path=str(chroma_path))
    collection = client.get_collection("ret_test")
    bm25 = BM25Index.from_chunks(chunks)

    retriever = HybridRetriever(
        bm25_index=bm25,
        chroma_collection=collection,
        embedder=embedder,
        rrf_k=60,
    )

    kw_hits = retriever.retrieve("session pool", mode="keyword", top_k=2)
    assert kw_hits
    assert kw_hits[0].chunk.chunk_id == "issue-1-0"
    assert kw_hits[0].mode == "keyword"
    assert kw_hits[0].score > 0.0

    dense_hits = retriever.retrieve("migration schema", mode="dense", top_k=2)
    assert dense_hits
    assert dense_hits[0].chunk.chunk_id == "issue-2-0"
    assert dense_hits[0].mode == "dense"
    assert dense_hits[0].dense_similarity == pytest.approx(dense_hits[0].score)

    hybrid_hits = retriever.retrieve("session timeout", mode="hybrid", top_k=3)
    assert hybrid_hits
    assert hybrid_hits[0].chunk.chunk_id == "issue-1-0"
    assert hybrid_hits[0].mode == "hybrid"
    assert hybrid_hits[0].keyword_rank == 1
    assert hybrid_hits[0].dense_rank == 1
    assert hybrid_hits[0].dense_similarity is not None
    assert hybrid_hits[0].dense_similarity == pytest.approx(1.0)

    # Unrelated query yields no keyword matches.
    assert retriever.retrieve("quantum banana xylophone", mode="keyword", top_k=3) == []
