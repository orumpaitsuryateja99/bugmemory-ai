"""Offline FastAPI endpoint tests using TestClient and injected fakes."""

from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from bugmemory.api import create_app
from bugmemory.config import Settings
from bugmemory.db import connect, init_db, upsert_issues
from bugmemory.generator import BugReportGenerator
from bugmemory.indexer import BM25Index
from bugmemory.retriever import HybridRetriever
from bugmemory.router import LLMRouterError
from bugmemory.schemas import (
    BugReportDraft,
    Chunk,
    Issue,
    LLMCallResult,
    RetrievedChunk,
    TokenUsage,
)


def _seed_db(db_path: Path) -> None:
    now = datetime(2025, 1, 1, tzinfo=timezone.utc)
    conn = connect(db_path)
    init_db(conn)
    upsert_issues(
        conn,
        [
            Issue(
                id=77,
                repo="fastapi/sqlmodel",
                number=7,
                title="Refresh fails after rollback",
                body="Session refresh raises InvalidRequestError.",
                state="closed",
                labels=["bug"],
                author="alice",
                created_at=now,
                updated_at=now,
                closed_at=now,
                url="https://github.com/fastapi/sqlmodel/issues/7",
                comments_count=0,
                comments=[],
            )
        ],
    )
    conn.close()


class FakeRetriever(HybridRetriever):
    """Returns canned evidence chunks per retrieval mode."""

    def __init__(self, bm25_index: BM25Index) -> None:
        super().__init__(bm25_index=bm25_index, chroma_collection=object())

    def retrieve(self, query: str, *, mode: str = "hybrid", top_k: int = 5) -> list[RetrievedChunk]:
        if "nothing" in query:
            return []
        score = {"keyword": 4.2, "dense": 0.85, "hybrid": 0.032}[mode]
        return [
            RetrievedChunk(
                chunk=Chunk(
                    chunk_id="issue-77-0",
                    issue_id=77,
                    issue_number=7,
                    source_type="issue",
                    url="https://github.com/fastapi/sqlmodel/issues/7",
                    title="Refresh fails after rollback",
                    text="Session refresh raises InvalidRequestError.",
                ),
                score=score,
                mode=mode,  # type: ignore[arg-type]
                dense_similarity=0.85 if mode in ("dense", "hybrid") else None,
            )
        ]


def _make_client(tmp_path: Path) -> TestClient:
    db_path = tmp_path / "bugmemory.db"
    _seed_db(db_path)
    settings = Settings(db_path=db_path)
    bm25 = BM25Index.from_chunks(
        [
            Chunk(
                chunk_id="issue-77-0",
                issue_id=77,
                issue_number=7,
                source_type="issue",
                url="https://github.com/fastapi/sqlmodel/issues/7",
                title="Refresh fails after rollback",
                text="Session refresh raises InvalidRequestError.",
            )
        ]
    )

    def fake_llm(_query: str, _ev: Sequence[RetrievedChunk]) -> LLMCallResult:
        return LLMCallResult(
            draft=BugReportDraft(
                summary="Rollback expires session objects.",
                likely_root_cause="InvalidRequestError on refresh after rollback.",
                suggested_fix="Re-query or commit cleanly.",
                cited_issue_ids=[77],
            ),
            model_used="gemini/gemini-3.5-flash-lite",
            fallback_triggered=False,
            latency_ms=42.5,
            token_usage=TokenUsage(prompt_tokens=80, completion_tokens=20, total_tokens=100),
            estimated_cost_usd=0.0001,
        )

    app = create_app(
        settings=settings,
        retriever=FakeRetriever(bm25_index=bm25),
        generator=BugReportGenerator(llm_fn=fake_llm),
    )
    return TestClient(app)


def test_health_and_issue_endpoints(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "db_issues": 1,
        "chroma_ready": True,
        "bm25_ready": True,
    }

    found = client.get("/issues/77")
    assert found.status_code == 200
    assert found.json()["id"] == 77
    assert found.json()["title"] == "Refresh fails after rollback"

    missing = client.get("/issues/9999")
    assert missing.status_code == 404


def test_analyze_endpoint_modes_and_abstention(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    for mode in ("keyword", "dense", "hybrid"):
        resp = client.post("/analyze", json={"query": "refresh error", "mode": mode, "top_k": 3})
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["mode"] == mode
        assert data["cited_issue_ids"] == [77]
        assert data["citations"][0]["url"] == "https://github.com/fastapi/sqlmodel/issues/7"
        assert data["model_used"] == "gemini/gemini-3.5-flash-lite"
        assert data["fallback_triggered"] is False
        assert data["latency_ms"] == 42.5
        assert data["token_usage"]["total_tokens"] == 100
        assert data["estimated_cost_usd"] == 0.0001

    abstained = client.post("/analyze", json={"query": "nothing matches", "mode": "hybrid"})
    assert abstained.status_code == 200
    assert abstained.json()["status"] == "abstained"

    invalid = client.post("/analyze", json={"query": "test", "mode": "invalid_mode"})
    assert invalid.status_code == 422


def test_analyze_returns_502_on_upstream_llm_error(tmp_path: Path) -> None:
    db_path = tmp_path / "bugmemory.db"
    _seed_db(db_path)
    settings = Settings(db_path=db_path)
    bm25 = BM25Index.from_chunks(
        [
            Chunk(
                chunk_id="issue-77-0",
                issue_id=77,
                issue_number=7,
                source_type="issue",
                url="https://github.com/fastapi/sqlmodel/issues/7",
                title="Refresh fails after rollback",
                text="Session refresh raises InvalidRequestError.",
            )
        ]
    )

    def failing_llm(_query: str, _ev: Sequence[RetrievedChunk]) -> BugReportDraft:
        raise LLMRouterError("All deployments returned 503 Service Unavailable")

    app = create_app(
        settings=settings,
        retriever=FakeRetriever(bm25_index=bm25),
        generator=BugReportGenerator(llm_fn=failing_llm),
    )
    client = TestClient(app)

    resp = client.post("/analyze", json={"query": "refresh error", "mode": "hybrid"})
    assert resp.status_code == 502
    body = resp.json()
    assert "detail" in body
    assert "Upstream LLM request failed" in body["detail"]
