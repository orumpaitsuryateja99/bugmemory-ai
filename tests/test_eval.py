"""Unit tests for the retrieval evaluation math and runner (`bugmemory.eval`)."""

from pathlib import Path

import pytest

from bugmemory.config import Settings
from bugmemory.eval import (
    EvalQuery,
    dedupe_issue_ids,
    evaluate_mode,
    format_markdown_table,
    is_offline_abstained,
    percentile,
    recall_at_k,
    reciprocal_rank,
    run_evaluation,
)
from bugmemory.schemas import Chunk, RetrievalMode, RetrievedChunk


def _make_chunk(
    chunk_id: str,
    issue_id: int,
    score: float,
    mode: RetrievalMode = "hybrid",
    dense_similarity: float | None = 0.75,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=chunk_id,
            issue_id=issue_id,
            issue_number=issue_id,
            source_type="issue",
            url=f"https://github.com/fastapi/sqlmodel/issues/{issue_id}",
            title=f"Issue {issue_id}",
            text="sample text",
        ),
        score=score,
        mode=mode,
        dense_similarity=dense_similarity,
    )


def test_dedupe_issue_ids_preserves_first_seen_order() -> None:
    evidence = [
        _make_chunk("c1", 100, 0.9),
        _make_chunk("c2", 200, 0.8),
        _make_chunk("c3", 100, 0.7),
        _make_chunk("c4", 300, 0.6),
        _make_chunk("c5", 200, 0.5),
    ]
    assert dedupe_issue_ids(evidence) == [100, 200, 300]


def test_recall_at_k_math() -> None:
    # Full hit within top 5
    assert recall_at_k([10, 20, 30, 40, 50], [20, 40], k=5) == pytest.approx(1.0)
    # Partial hit (1 of 2 expected in top 5; 6th item is ignored)
    assert recall_at_k([10, 20, 30, 40, 50, 60], [20, 60], k=5) == pytest.approx(0.5)
    # Complete miss
    assert recall_at_k([10, 20, 30], [99], k=5) == pytest.approx(0.0)
    # Empty expected list returns 0.0
    assert recall_at_k([10, 20], [], k=5) == pytest.approx(0.0)


def test_reciprocal_rank_math() -> None:
    assert reciprocal_rank([10, 20, 30], [10]) == pytest.approx(1.0)
    assert reciprocal_rank([10, 20, 30], [30]) == pytest.approx(1.0 / 3.0)
    # Multiple expected issues: earliest hit determines rank
    assert reciprocal_rank([10, 20, 30, 40], [40, 20]) == pytest.approx(0.5)
    # Complete miss
    assert reciprocal_rank([10, 20, 30], [99]) == pytest.approx(0.0)
    # Empty expected
    assert reciprocal_rank([10, 20], []) == pytest.approx(0.0)


def test_percentile_linear_interpolation() -> None:
    assert percentile([], 50) == 0.0
    assert percentile([42.0], 95) == pytest.approx(42.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == pytest.approx(25.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 95) == pytest.approx(38.5)
    with pytest.raises(ValueError):
        percentile([1.0, 2.0], 101)


def test_is_offline_abstained_thresholds() -> None:
    thresholds: dict[RetrievalMode, float] = {
        "keyword": 0.5,
        "dense": 0.25,
        "hybrid": 0.015,
    }
    assert is_offline_abstained([], "keyword", thresholds) is True
    assert is_offline_abstained([_make_chunk("c1", 1, 0.49, "keyword")], "keyword", thresholds) is True
    assert is_offline_abstained([_make_chunk("c1", 1, 0.50, "keyword")], "keyword", thresholds) is False
    assert is_offline_abstained([_make_chunk("c1", 1, 0.20, "dense", dense_similarity=0.20)], "dense", thresholds) is True
    assert is_offline_abstained([_make_chunk("c1", 1, 0.02, "hybrid", dense_similarity=0.80)], "hybrid", thresholds) is False
    assert is_offline_abstained([_make_chunk("c1", 1, 0.03, "hybrid", dense_similarity=0.10)], "hybrid", thresholds) is True
    assert is_offline_abstained([_make_chunk("c1", 1, 0.03, "hybrid", dense_similarity=None)], "hybrid", thresholds) is True


class _FakeRetriever:
    def __init__(self, responses: dict[str, list[RetrievedChunk]]) -> None:
        self.responses = responses

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        return self.responses.get(query, [])[:top_k]


def test_evaluate_mode_aggregates_deduped_metrics() -> None:
    queries = [
        EvalQuery(id="q1", query="bug one", expected_issue_ids=[101]),
        EvalQuery(id="q2", query="bug two", expected_issue_ids=[202]),
        EvalQuery(id="oos1", query="unrelated k8s", expected_issue_ids=[], expected_abstain=True),
    ]
    retriever = _FakeRetriever(
        {
            # Duplicate chunks for 999 should not push 101 down to rank 3.
            "bug one": [
                _make_chunk("c1", 999, 0.9),
                _make_chunk("c2", 999, 0.8),
                _make_chunk("c3", 101, 0.7),
            ],
            "bug two": [
                _make_chunk("c4", 202, 0.9),
            ],
            "unrelated k8s": [
                _make_chunk("c5", 500, 0.005),
            ],
        }
    )
    thresholds: dict[RetrievalMode, float] = {"keyword": 0.5, "dense": 0.25, "hybrid": 0.015}

    metrics, results = evaluate_mode(
        mode="hybrid",
        queries=queries,
        retriever=retriever,
        thresholds=thresholds,
        top_k=5,
    )

    assert len(results) == 3
    assert metrics.num_in_scope == 2
    assert metrics.num_out_of_scope == 1
    assert metrics.recall_at_5 == pytest.approx(1.0)
    # q1 hit at deduped rank 2 (0.5), q2 hit at rank 1 (1.0) => mean 0.75
    assert metrics.mrr == pytest.approx(0.75)
    assert metrics.abstention_hits == 1
    assert metrics.abstention_accuracy == pytest.approx(1.0)


def test_format_markdown_table_contains_all_modes(tmp_path: Path) -> None:
    dataset_file = tmp_path / "dataset.json"
    dataset_file.write_text(
        '[{"id": "q1", "query": "test", "expected_issue_ids": [1], "expected_abstain": false}]',
        encoding="utf-8",
    )
    retriever = _FakeRetriever({"test": [_make_chunk("c1", 1, 0.9)]})
    report = run_evaluation(
        dataset_path=dataset_file,
        retriever=retriever,
        settings=Settings(),
    )
    table = format_markdown_table(report)
    assert "| Mode | Recall@5 | MRR | p50 Latency (ms) | p95 Latency (ms) | Abstention Accuracy |" in table
    assert "`keyword`" in table
    assert "`dense`" in table
    assert "`hybrid`" in table
