"""Structured Gemini bug report generation with strict citation validation."""

from collections.abc import Callable, Sequence
from typing import Any

from bugmemory.config import Settings
from bugmemory.schemas import (
    AnalysisResponse,
    BugReportDraft,
    Citation,
    RetrievalMode,
    RetrievedChunk,
)

DraftGeneratorFn = Callable[[str, Sequence[RetrievedChunk]], BugReportDraft]

SYSTEM_INSTRUCTION = (
    "You are BugMemory AI, a strict evidence-grounded bug investigation assistant. "
    "Use ONLY the provided GitHub issue and comment evidence to answer the query. "
    "Every claim must be supported by one or more cited_issue_ids drawn strictly from "
    "the supplied evidence blocks. Never invent issue IDs. If the evidence is weak, "
    "unrelated, or insufficient to answer the query, set insufficient_evidence=true "
    "and leave cited_issue_ids empty."
)


def validate_citations(
    draft: BugReportDraft,
    evidence: Sequence[RetrievedChunk],
) -> tuple[bool, list[int], list[int]]:
    """Validate that every cited issue_id appears in the retrieved evidence.

    Returns:
        `(is_valid, valid_unique_ids, invalid_unique_ids)`.
    """
    allowed_ids = {item.chunk.issue_id for item in evidence}
    valid_ids: list[int] = []
    invalid_ids: list[int] = []
    seen_valid: set[int] = set()
    seen_invalid: set[int] = set()

    for issue_id in draft.cited_issue_ids:
        if issue_id in allowed_ids:
            if issue_id not in seen_valid:
                valid_ids.append(issue_id)
                seen_valid.add(issue_id)
        else:
            if issue_id not in seen_invalid:
                invalid_ids.append(issue_id)
                seen_invalid.add(issue_id)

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


def format_evidence_prompt(query: str, evidence: Sequence[RetrievedChunk]) -> str:
    """Render the query and retrieved chunks into a grounded prompt."""
    blocks = []
    for idx, item in enumerate(evidence, start=1):
        c = item.chunk
        blocks.append(
            f"[Evidence {idx}] issue_id={c.issue_id} | issue_number={c.issue_number} "
            f"| chunk_id={c.chunk_id} | url={c.url} | score={item.score:.4f}\n"
            f"{c.text}"
        )
    evidence_text = "\n\n---\n\n".join(blocks)
    return (
        f"User Query:\n{query}\n\n"
        f"Retrieved Evidence:\n{evidence_text}\n\n"
        "Respond strictly matching the JSON schema."
    )


class GeminiStructuredCaller:
    """Calls `google-genai` with Pydantic structured JSON output."""

    def __init__(self, *, api_key: str | None, model: str = "gemini-3.5-flash-lite") -> None:
        self.api_key = api_key
        self.model = model
        self._client: Any = None

    def _get_client(self) -> Any:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured in the environment or .env")
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def __call__(self, query: str, evidence: Sequence[RetrievedChunk]) -> BugReportDraft:
        from google.genai import types

        client = self._get_client()
        response = client.models.generate_content(
            model=self.model,
            contents=format_evidence_prompt(query, evidence),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=BugReportDraft,
                temperature=0.0,
            ),
        )
        if getattr(response, "parsed", None) is not None and isinstance(
            response.parsed, BugReportDraft
        ):
            return response.parsed
        return BugReportDraft.model_validate_json(response.text)


class BugReportGenerator:
    """Applies abstention gating, structured generation, and strict citation validation."""

    def __init__(
        self,
        *,
        llm_fn: DraftGeneratorFn,
        min_keyword_score: float = 0.5,
        min_dense_score: float = 0.25,
        min_hybrid_score: float = 0.015,
    ) -> None:
        self.llm_fn = llm_fn
        self.thresholds: dict[RetrievalMode, float] = {
            "keyword": min_keyword_score,
            "dense": min_dense_score,
            "hybrid": min_hybrid_score,
        }

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        llm_fn: DraftGeneratorFn | None = None,
    ) -> "BugReportGenerator":
        """Create a generator configured from runtime `Settings`."""
        caller = llm_fn or GeminiStructuredCaller(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
        )
        return cls(
            llm_fn=caller,
            min_keyword_score=settings.min_keyword_score,
            min_dense_score=settings.min_dense_score,
            min_hybrid_score=settings.min_hybrid_score,
        )

    def _check_evidence_strength(
        self,
        mode: RetrievalMode,
        evidence: Sequence[RetrievedChunk],
    ) -> str | None:
        if not evidence:
            return "No relevant evidence chunks were retrieved."
        top_score = evidence[0].score
        threshold = self.thresholds[mode]
        if top_score < threshold:
            return (
                f"Top {mode} retrieval score ({top_score:.4f}) is below "
                f"the abstention threshold ({threshold:.4f})."
            )
        return None

    def generate(
        self,
        *,
        query: str,
        mode: RetrievalMode,
        evidence: Sequence[RetrievedChunk],
    ) -> AnalysisResponse:
        """Generate a validated bug report or return an explicit abstention."""
        evidence_list = list(evidence)
        weak_reason = self._check_evidence_strength(mode, evidence_list)
        if weak_reason is not None:
            return AnalysisResponse(
                status="abstained",
                mode=mode,
                query=query,
                abstention_reason=weak_reason,
                evidence=evidence_list,
            )

        draft = self.llm_fn(query, evidence_list)

        if draft.insufficient_evidence:
            return AnalysisResponse(
                status="abstained",
                mode=mode,
                query=query,
                abstention_reason="Model determined the retrieved evidence is insufficient.",
                evidence=evidence_list,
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
            )
        if not is_valid:
            return AnalysisResponse(
                status="abstained",
                mode=mode,
                query=query,
                abstention_reason="Citation validation failed: no retrieved issue_id was cited.",
                evidence=evidence_list,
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
        )
