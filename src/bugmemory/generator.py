"""Structured bug report generation with LiteLLM routing and strict citation validation."""

from collections.abc import Callable, Sequence
import time

from bugmemory.config import Settings
from bugmemory.observability import ObservabilityClient
from bugmemory.router import LLMRouter, SYSTEM_INSTRUCTION, format_evidence_prompt
from bugmemory.schemas import (
    AnalysisResponse,
    BugReportDraft,
    Citation,
    LLMCallResult,
    RetrievalMode,
    RetrievedChunk,
)

DraftGeneratorFn = Callable[[str, Sequence[RetrievedChunk]], BugReportDraft | LLMCallResult]

__all__ = [
    "BugReportGenerator",
    "DraftGeneratorFn",
    "SYSTEM_INSTRUCTION",
    "build_citations",
    "check_abstention_gate",
    "format_evidence_prompt",
    "max_dense_similarity",
    "validate_citations",
]


def max_dense_similarity(evidence: Sequence[RetrievedChunk]) -> float | None:
    """Return the highest raw cosine similarity present in retrieved chunks."""
    sims: list[float] = []
    for item in evidence:
        if item.dense_similarity is not None:
            sims.append(item.dense_similarity)
        elif item.mode == "dense":
            sims.append(item.score)
    return max(sims) if sims else None


def check_abstention_gate(
    mode: RetrievalMode,
    evidence: Sequence[RetrievedChunk],
    *,
    min_keyword_score: float = 0.5,
    min_dense_similarity: float = 0.45,
    min_hybrid_score: float = 0.015,
) -> str | None:
    """Return an abstention reason when evidence fails offline thresholds, else None."""
    if not evidence:
        return "No relevant evidence chunks were retrieved."

    if mode == "keyword":
        top_score = evidence[0].score
        if top_score < min_keyword_score:
            return (
                f"Top keyword retrieval score ({top_score:.4f}) is below "
                f"the abstention threshold ({min_keyword_score:.4f})."
            )
        return None

    top_sim = max_dense_similarity(evidence)
    if mode == "dense":
        if top_sim is None or top_sim < min_dense_similarity:
            sim_display = "None" if top_sim is None else f"{top_sim:.4f}"
            return (
                f"Top dense similarity ({sim_display}) is below "
                f"the abstention threshold ({min_dense_similarity:.4f})."
            )
        return None

    # Hybrid mode gates strictly on raw dense cosine similarity so RRF rank scores
    # alone cannot send out-of-scope queries to an LLM.
    if top_sim is None:
        return (
            "Hybrid retrieval returned no dense similarity matches to meet "
            f"the abstention threshold ({min_dense_similarity:.4f})."
        )
    if top_sim < min_dense_similarity:
        return (
            f"Top dense similarity ({top_sim:.4f}) in hybrid results is below "
            f"the abstention threshold ({min_dense_similarity:.4f})."
        )
    top_score = evidence[0].score
    if top_score < min_hybrid_score:
        return (
            f"Top hybrid retrieval score ({top_score:.4f}) is below "
            f"the abstention threshold ({min_hybrid_score:.4f})."
        )
    return None


def validate_citations(
    draft: BugReportDraft,
    evidence: Sequence[RetrievedChunk],
) -> tuple[bool, list[int], list[int]]:
    """Validate that every cited issue_id (or matching issue_number) is in evidence.

    Human-readable GitHub ``issue_number`` values (e.g., ``52``) are normalized
    deterministically to their corresponding retrieved ``issue_id`` when present.

    Returns:
        `(is_valid, valid_unique_ids, invalid_unique_ids)`.
    """
    allowed_ids = {item.chunk.issue_id for item in evidence}
    number_to_id: dict[int, int] = {}
    for item in evidence:
        number_to_id.setdefault(item.chunk.issue_number, item.chunk.issue_id)

    valid_ids: list[int] = []
    invalid_ids: list[int] = []
    seen_valid: set[int] = set()
    seen_invalid: set[int] = set()

    for cited in draft.cited_issue_ids:
        if cited in allowed_ids:
            resolved_id = cited
        elif cited in number_to_id:
            resolved_id = number_to_id[cited]
        else:
            if cited not in seen_invalid:
                invalid_ids.append(cited)
                seen_invalid.add(cited)
            continue

        if resolved_id not in seen_valid:
            valid_ids.append(resolved_id)
            seen_valid.add(resolved_id)

    is_valid = len(invalid_ids) == 0 and len(valid_ids) > 0
    return is_valid, valid_ids, invalid_ids


def build_citations(
    valid_issue_ids: Sequence[int],
    evidence: Sequence[RetrievedChunk],
) -> list[Citation]:
    """Map validated issue IDs to their highest-ranked retrieved chunk URL."""
    first_chunk_by_issue: dict[int, RetrievedChunk] = {}
    for item in evidence:
        first_chunk_by_issue.setdefault(item.chunk.issue_id, item)

    return [
        Citation(
            issue_id=issue_id,
            url=first_chunk_by_issue[issue_id].chunk.url,
            chunk_id=first_chunk_by_issue[issue_id].chunk.chunk_id,
        )
        for issue_id in valid_issue_ids
        if issue_id in first_chunk_by_issue
    ]


class BugReportGenerator:
    """Applies abstention gating, routed LLM generation, and strict citation validation."""

    def __init__(
        self,
        *,
        llm_fn: DraftGeneratorFn,
        min_keyword_score: float = 0.5,
        min_dense_similarity: float = 0.45,
        min_hybrid_score: float = 0.015,
        observability: ObservabilityClient | None = None,
    ) -> None:
        self.llm_fn = llm_fn
        self.min_keyword_score = min_keyword_score
        self.min_dense_similarity = min_dense_similarity
        self.min_hybrid_score = min_hybrid_score
        self.thresholds: dict[RetrievalMode, float] = {
            "keyword": min_keyword_score,
            "dense": min_dense_similarity,
            "hybrid": min_hybrid_score,
        }
        self.observability = observability or ObservabilityClient(enabled=False)

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        llm_fn: DraftGeneratorFn | None = None,
        observability: ObservabilityClient | None = None,
    ) -> "BugReportGenerator":
        """Create a generator configured from runtime `Settings`."""
        caller = llm_fn or LLMRouter.from_settings(settings)
        return cls(
            llm_fn=caller,
            min_keyword_score=settings.min_keyword_score,
            min_dense_similarity=settings.min_dense_similarity,
            min_hybrid_score=settings.min_hybrid_score,
            observability=observability,
        )

    def _call_llm(self, query: str, evidence: Sequence[RetrievedChunk]) -> LLMCallResult:
        start = time.perf_counter()
        raw = self.llm_fn(query, evidence)
        if isinstance(raw, LLMCallResult):
            return raw
        elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
        return LLMCallResult(
            draft=raw,
            model_used="custom-injected",
            fallback_triggered=False,
            latency_ms=elapsed_ms,
        )

    def generate(
        self,
        *,
        query: str,
        mode: RetrievalMode,
        evidence: Sequence[RetrievedChunk],
    ) -> AnalysisResponse:
        """Generate a validated bug report or return an explicit abstention."""
        evidence_list = list(evidence)
        weak_reason = check_abstention_gate(
            mode,
            evidence_list,
            min_keyword_score=self.min_keyword_score,
            min_dense_similarity=self.min_dense_similarity,
            min_hybrid_score=self.min_hybrid_score,
        )
        if weak_reason is not None:
            return AnalysisResponse(
                status="abstained",
                mode=mode,
                query=query,
                abstention_reason=weak_reason,
                evidence=evidence_list,
            )

        with self.observability.observe(
            name="bugmemory.generate",
            as_type="generation",
            input_data={"query": query, "mode": mode, "evidence_count": len(evidence_list)},
        ) as gen_obs:
            call_result = self._call_llm(query, evidence_list)
            self.observability.safe_update(
                gen_obs,
                model=call_result.model_used,
                output=call_result.draft.model_dump(),
                metadata={
                    "fallback_triggered": call_result.fallback_triggered,
                    "latency_ms": call_result.latency_ms,
                },
                usage_details={
                    "input": call_result.token_usage.prompt_tokens,
                    "output": call_result.token_usage.completion_tokens,
                    "total": call_result.token_usage.total_tokens,
                },
                cost_details=(
                    {"total": call_result.estimated_cost_usd}
                    if call_result.estimated_cost_usd is not None
                    else None
                ),
            )

        draft = call_result.draft
        meta = {
            "model_used": call_result.model_used,
            "fallback_triggered": call_result.fallback_triggered,
            "latency_ms": call_result.latency_ms,
            "token_usage": call_result.token_usage,
            "estimated_cost_usd": call_result.estimated_cost_usd,
        }

        if draft.insufficient_evidence:
            return AnalysisResponse(
                status="abstained",
                mode=mode,
                query=query,
                abstention_reason="Model determined the retrieved evidence is insufficient.",
                evidence=evidence_list,
                **meta,
            )

        is_valid, valid_ids, invalid_ids = validate_citations(draft, evidence_list)
        if invalid_ids:
            return AnalysisResponse(
                status="abstained",
                mode=mode,
                query=query,
                abstention_reason=(
                    f"Citation validation failed: invented issue_id(s) {invalid_ids} "
                    "were not present in retrieved evidence."
                ),
                evidence=evidence_list,
                **meta,
            )
        if not is_valid:
            return AnalysisResponse(
                status="abstained",
                mode=mode,
                query=query,
                abstention_reason="Citation validation failed: no retrieved issue_id was cited.",
                evidence=evidence_list,
                **meta,
            )

        return AnalysisResponse(
            status="ok",
            mode=mode,
            query=query,
            summary=draft.summary,
            likely_root_cause=draft.likely_root_cause,
            suggested_fix=draft.suggested_fix,
            cited_issue_ids=valid_ids,
            citations=build_citations(valid_ids, evidence_list),
            evidence=evidence_list,
            **meta,
        )
