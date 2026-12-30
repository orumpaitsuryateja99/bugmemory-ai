"""Automated retrieval evaluation suite for BugMemory AI.

Benchmarks `keyword` (BM25), `dense` (ChromaDB), and `hybrid` (RRF) retrieval
across a golden JSON dataset and reports Recall@5, MRR, p50/p95 latency (ms),
and abstention accuracy (offline threshold gating by default, or `--with-llm`).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field

from bugmemory.config import Settings
from bugmemory.generator import (
    BugReportGenerator,
    check_abstention_gate,
    max_dense_similarity,
)
from bugmemory.retriever import HybridRetriever
from bugmemory.schemas import RetrievalMode, RetrievedChunk

RETRIEVAL_MODES: tuple[RetrievalMode, ...] = ("keyword", "dense", "hybrid")


class RetrieverProtocol(Protocol):
    """Minimal retrieval interface required by the evaluation runner."""

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
    ) -> list[RetrievedChunk]: ...


class EvalQuery(BaseModel):
    """Single golden evaluation query loaded from `eval/dataset.json`."""

    id: str
    query: str = Field(min_length=1)
    expected_issue_ids: list[int] = Field(default_factory=list)
    expected_abstain: bool = False
    notes: str | None = None


class QueryEvalResult(BaseModel):
    """Evaluation outcome for a single `(mode, query)` pair."""

    query_id: str
    mode: RetrievalMode
    expected_abstain: bool
    expected_issue_ids: list[int]
    retrieved_issue_ids: list[int]
    top_score: float | None = None
    top_dense_similarity: float | None = None
    recall_at_5: float | None = None
    reciprocal_rank: float | None = None
    latency_ms: float = Field(ge=0)
    abstained: bool
    abstention_correct: bool | None = None


class ModeMetrics(BaseModel):
    """Aggregate benchmark metrics for a single retrieval mode."""

    mode: RetrievalMode
    num_in_scope: int = Field(ge=0)
    num_out_of_scope: int = Field(ge=0)
    recall_at_5: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)
    p50_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    abstention_hits: int = Field(ge=0)
    abstention_accuracy: float = Field(ge=0.0, le=1.0)


class EvalReport(BaseModel):
    """Structured evaluation report saved to `eval/latest_report.json`."""

    generated_at: datetime
    dataset_path: str
    top_k: int = Field(ge=1)
    with_llm: bool
    thresholds: dict[RetrievalMode, float]
    metrics: list[ModeMetrics]
    results: list[QueryEvalResult]


def dedupe_issue_ids(evidence: Sequence[RetrievedChunk]) -> list[int]:
    """Return unique `issue_id`s in first-seen rank order.

    Multiple chunks can belong to the same GitHub issue; deduplicating by first
    occurrence ensures issue-level Recall@5 and MRR reflect the best rank per
    issue rather than letting duplicate chunks consume top-k slots.
    """
    seen: set[int] = set()
    ordered: list[int] = []
    for item in evidence:
        issue_id = item.chunk.issue_id
        if issue_id not in seen:
            seen.add(issue_id)
            ordered.append(issue_id)
    return ordered


def recall_at_k(
    retrieved_issue_ids: Sequence[int],
    expected_issue_ids: Sequence[int],
    *,
    k: int = 5,
) -> float:
    """Compute issue-level Recall@k for a single query."""
    if k <= 0 or not expected_issue_ids:
        return 0.0
    expected_set = set(expected_issue_ids)
    top_k_hits = set(retrieved_issue_ids[:k])
    return len(top_k_hits & expected_set) / len(expected_set)


def reciprocal_rank(
    retrieved_issue_ids: Sequence[int],
    expected_issue_ids: Sequence[int],
) -> float:
    """Compute Reciprocal Rank (1 / rank of first relevant issue, 1-indexed)."""
    if not expected_issue_ids:
        return 0.0
    expected_set = set(expected_issue_ids)
    for rank, issue_id in enumerate(retrieved_issue_ids, start=1):
        if issue_id in expected_set:
            return 1.0 / rank
    return 0.0


def percentile(values: Sequence[float], p: float) -> float:
    """Compute linear-interpolated percentile `p` in `[0, 100]`."""
    if not values:
        return 0.0
    if not (0.0 <= p <= 100.0):
        raise ValueError("p must be between 0 and 100")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (p / 100.0) * (len(ordered) - 1)
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return float(ordered[lower])
    fraction = pos - lower
    return float(ordered[lower] + fraction * (ordered[upper] - ordered[lower]))


def is_offline_abstained(
    evidence: Sequence[RetrievedChunk],
    mode: RetrievalMode,
    thresholds: dict[RetrievalMode, float],
    *,
    min_dense_similarity: float | None = None,
) -> bool:
    """Check whether retrieval abstains offline using `Settings` score thresholds."""
    dense_threshold = (
        min_dense_similarity
        if min_dense_similarity is not None
        else thresholds.get("dense", 0.25)
    )
    reason = check_abstention_gate(
        mode,
        evidence,
        min_keyword_score=thresholds.get("keyword", 0.5),
        min_dense_similarity=dense_threshold,
        min_hybrid_score=thresholds.get("hybrid", 0.015),
    )
    return reason is not None


def load_dataset(path: Path) -> list[EvalQuery]:
    """Load and validate the golden evaluation dataset JSON file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON list of evaluation queries in {path}")
    return [EvalQuery.model_validate(item) for item in raw]


def evaluate_mode(
    *,
    mode: RetrievalMode,
    queries: Sequence[EvalQuery],
    retriever: RetrieverProtocol,
    thresholds: dict[RetrievalMode, float],
    top_k: int = 5,
    generator: BugReportGenerator | None = None,
) -> tuple[ModeMetrics, list[QueryEvalResult]]:
    """Run retrieval evaluation for a single mode across all golden queries."""
    # Single warm-up query so one-time embedding model loading doesn't skew p95.
    if queries:
        retriever.retrieve(queries[0].query, mode=mode, top_k=top_k)

    results: list[QueryEvalResult] = []
    latencies_ms: list[float] = []
    recalls: list[float] = []
    rrs: list[float] = []
    abstention_hits = 0
    num_out_of_scope = 0

    for item in queries:
        start = time.perf_counter()
        evidence = retriever.retrieve(item.query, mode=mode, top_k=top_k)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        latencies_ms.append(elapsed_ms)

        retrieved_ids = dedupe_issue_ids(evidence)
        top_score = evidence[0].score if evidence else None
        top_sim = max_dense_similarity(evidence)

        if generator is not None and item.expected_abstain:
            response = generator.generate(
                query=item.query,
                mode=mode,
                evidence=evidence,
            )
            abstained = response.status == "abstained"
        else:
            abstained = is_offline_abstained(evidence, mode, thresholds)

        if item.expected_abstain:
            num_out_of_scope += 1
            abstention_correct = abstained
            if abstained:
                abstention_hits += 1
            recall_val = None
            rr_val = None
        else:
            abstention_correct = None
            recall_val = recall_at_k(retrieved_ids, item.expected_issue_ids, k=5)
            rr_val = reciprocal_rank(retrieved_ids, item.expected_issue_ids)
            recalls.append(recall_val)
            rrs.append(rr_val)

        results.append(
            QueryEvalResult(
                query_id=item.id,
                mode=mode,
                expected_abstain=item.expected_abstain,
                expected_issue_ids=item.expected_issue_ids,
                retrieved_issue_ids=retrieved_ids,
                top_score=top_score,
                top_dense_similarity=top_sim,
                recall_at_5=recall_val,
                reciprocal_rank=rr_val,
                latency_ms=elapsed_ms,
                abstained=abstained,
                abstention_correct=abstention_correct,
            )
        )

    num_in_scope = len(recalls)
    metrics = ModeMetrics(
        mode=mode,
        num_in_scope=num_in_scope,
        num_out_of_scope=num_out_of_scope,
        recall_at_5=(sum(recalls) / num_in_scope) if num_in_scope else 0.0,
        mrr=(sum(rrs) / num_in_scope) if num_in_scope else 0.0,
        p50_latency_ms=percentile(latencies_ms, 50.0),
        p95_latency_ms=percentile(latencies_ms, 95.0),
        abstention_hits=abstention_hits,
        abstention_accuracy=(
            abstention_hits / num_out_of_scope if num_out_of_scope else 0.0
        ),
    )
    return metrics, results


def run_evaluation(
    *,
    dataset_path: Path,
    retriever: RetrieverProtocol,
    settings: Settings,
    top_k: int = 5,
    with_llm: bool = False,
    generator: BugReportGenerator | None = None,
    modes: Sequence[RetrievalMode] = RETRIEVAL_MODES,
) -> EvalReport:
    """Evaluate all requested retrieval modes and return an `EvalReport`."""
    queries = load_dataset(dataset_path)
    thresholds: dict[RetrievalMode, float] = {
        "keyword": settings.min_keyword_score,
        "dense": settings.min_dense_similarity,
        "hybrid": settings.min_hybrid_score,
    }

    active_generator = generator
    if with_llm and active_generator is None:
        active_generator = BugReportGenerator.from_settings(settings)

    all_metrics: list[ModeMetrics] = []
    all_results: list[QueryEvalResult] = []
    for mode in modes:
        metrics, results = evaluate_mode(
            mode=mode,
            queries=queries,
            retriever=retriever,
            thresholds=thresholds,
            top_k=top_k,
            generator=active_generator if with_llm else None,
        )
        all_metrics.append(metrics)
        all_results.extend(results)

    return EvalReport(
        generated_at=datetime.now(timezone.utc),
        dataset_path=str(dataset_path),
        top_k=top_k,
        with_llm=with_llm,
        thresholds=thresholds,
        metrics=all_metrics,
        results=all_results,
    )


def format_markdown_table(report: EvalReport) -> str:
    """Render a clean Markdown comparison table from an `EvalReport`."""
    abstention_mode = "LLM + Thresholds" if report.with_llm else "Offline Thresholds"
    lines = [
        f"### BugMemory AI Retrieval Evaluation ({abstention_mode})",
        "",
        "| Mode | Recall@5 | MRR | p50 Latency (ms) | p95 Latency (ms) | Abstention Accuracy |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in report.metrics:
        abst_pct = f"{m.abstention_accuracy * 100:.1f}% ({m.abstention_hits}/{m.num_out_of_scope})"
        lines.append(
            f"| `{m.mode}` | {m.recall_at_5:.3f} | {m.mrr:.3f} | "
            f"{m.p50_latency_ms:.2f} | {m.p95_latency_ms:.2f} | {abst_pct} |"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for `bugmemory-eval`."""
    parser = argparse.ArgumentParser(
        prog="bugmemory-eval",
        description="Benchmark keyword, dense, and hybrid retrieval on a golden dataset.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval/dataset.json"),
        help="Path to the golden evaluation dataset JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("eval/latest_report.json"),
        help="Path where the structured JSON report will be saved.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve per query (default: 5).",
    )
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="Evaluate out-of-scope abstention through Gemini instead of offline thresholds only.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `bugmemory-eval` and `eval/run_eval.py`."""
    args = build_parser().parse_args(argv)
    settings = Settings()
    retriever = HybridRetriever.from_settings(settings)

    report = run_evaluation(
        dataset_path=args.dataset,
        retriever=retriever,
        settings=settings,
        top_k=args.top_k,
        with_llm=args.with_llm,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    print(format_markdown_table(report))
    print(f"\nSaved evaluation report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
