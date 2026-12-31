"""Offline unit tests for structured generation, citation validation, and abstention."""

from collections.abc import Sequence

from bugmemory.generator import BugReportGenerator, validate_citations
from bugmemory.schemas import BugReportDraft, Chunk, LLMCallResult, RetrievedChunk, TokenUsage


def _evidence(
    issue_id: int,
    score: float,
    mode: str = "hybrid",
    dense_similarity: float | None = 0.75,
    issue_number: int | None = None,
) -> RetrievedChunk:
    number = issue_number if issue_number is not None else issue_id
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=f"issue-{issue_id}-0",
            issue_id=issue_id,
            issue_number=number,
            source_type="issue",
            comment_id=None,
            url=f"https://github.com/fastapi/sqlmodel/issues/{number}",
            title=f"Issue {number}",
            text=f"Evidence text for issue {number}",
        ),
        score=score,
        mode=mode,  # type: ignore[arg-type]
        dense_similarity=dense_similarity,
    )


def test_validate_citations_accepts_only_retrieved_ids() -> None:
    evidence = [_evidence(10, 0.03), _evidence(20, 0.02)]
    draft_ok = BugReportDraft(
        summary="s",
        likely_root_cause="r",
        suggested_fix="f",
        cited_issue_ids=[10, 10, 20],
    )
    is_valid, valid_ids, invalid_ids = validate_citations(draft_ok, evidence)
    assert is_valid is True
    assert valid_ids == [10, 20]
    assert invalid_ids == []

    draft_bad = BugReportDraft(
        summary="s",
        likely_root_cause="r",
        suggested_fix="f",
        cited_issue_ids=[10, 999],
    )
    is_valid, valid_ids, invalid_ids = validate_citations(draft_bad, evidence)
    assert is_valid is False
    assert valid_ids == [10]
    assert invalid_ids == [999]


def test_validate_citations_normalizes_issue_number_to_issue_id() -> None:
    evidence = [
        _evidence(981822256, 0.032, issue_number=52),
        _evidence(1534043246, 0.025, issue_number=510),
    ]
    draft = BugReportDraft(
        summary="s",
        likely_root_cause="r",
        suggested_fix="f",
        cited_issue_ids=[52, 981822256, 510],
    )
    is_valid, valid_ids, invalid_ids = validate_citations(draft, evidence)
    assert is_valid is True
    assert valid_ids == [981822256, 1534043246]
    assert invalid_ids == []

    # Unknown issue number/ID must still be rejected.
    draft_unknown = BugReportDraft(
        summary="s",
        likely_root_cause="r",
        suggested_fix="f",
        cited_issue_ids=[52, 999],
    )
    is_valid, valid_ids, invalid_ids = validate_citations(draft_unknown, evidence)
    assert is_valid is False
    assert valid_ids == [981822256]
    assert invalid_ids == [999]


def test_generator_happy_path_maps_citations_to_urls() -> None:
    def fake_llm(_query: str, _ev: Sequence[RetrievedChunk]) -> BugReportDraft:
        return BugReportDraft(
            summary="Session is not committed before refresh.",
            likely_root_cause="Expired attributes after rollback.",
            suggested_fix="Commit or keep expire_on_commit=False.",
            cited_issue_ids=[10, 20],
            insufficient_evidence=False,
        )

    gen = BugReportGenerator(llm_fn=fake_llm, min_hybrid_score=0.015)
    resp = gen.generate(
        query="Why does refresh fail?",
        mode="hybrid",
        evidence=[_evidence(10, 0.032), _evidence(20, 0.025)],
    )
    assert resp.status == "ok"
    assert resp.cited_issue_ids == [10, 20]
    assert [c.url for c in resp.citations] == [
        "https://github.com/fastapi/sqlmodel/issues/10",
        "https://github.com/fastapi/sqlmodel/issues/20",
    ]
    assert resp.abstention_reason is None


def test_generator_abstains_without_calling_llm_when_evidence_empty_or_weak() -> None:
    called = False

    def spy_llm(_query: str, _ev: Sequence[RetrievedChunk]) -> BugReportDraft:
        nonlocal called
        called = True
        return BugReportDraft(
            summary="should not happen",
            likely_root_cause="n/a",
            suggested_fix="n/a",
            cited_issue_ids=[10],
        )

    gen = BugReportGenerator(
        llm_fn=spy_llm,
        min_keyword_score=1.0,
        min_dense_similarity=0.4,
        min_hybrid_score=0.02,
    )

    empty_resp = gen.generate(query="anything", mode="hybrid", evidence=[])
    assert empty_resp.status == "abstained"
    assert called is False

    weak_resp = gen.generate(
        query="weak match",
        mode="hybrid",
        evidence=[_evidence(10, 0.005, dense_similarity=0.8)],
    )
    assert weak_resp.status == "abstained"
    assert "below" in (weak_resp.abstention_reason or "")
    assert called is False

    # High RRF score must still abstain when raw dense similarity is too low.
    low_sim_resp = gen.generate(
        query="unrelated query",
        mode="hybrid",
        evidence=[_evidence(10, 0.032, dense_similarity=0.12)],
    )
    assert low_sim_resp.status == "abstained"
    assert "dense similarity" in (low_sim_resp.abstention_reason or "").lower()
    assert called is False

    # Keyword-only chunks (no dense similarity) in hybrid mode also abstain.
    no_sim_resp = gen.generate(
        query="keyword only",
        mode="hybrid",
        evidence=[_evidence(10, 0.032, dense_similarity=None)],
    )
    assert no_sim_resp.status == "abstained"
    assert called is False


def test_generator_propagates_router_metadata() -> None:
    def routed_llm(_query: str, _ev: Sequence[RetrievedChunk]) -> LLMCallResult:
        return LLMCallResult(
            draft=BugReportDraft(
                summary="Fixed via fallback.",
                likely_root_cause="Stale object.",
                suggested_fix="Call session.refresh().",
                cited_issue_ids=[10],
            ),
            model_used="gemini/gemini-2.5-flash",
            fallback_triggered=True,
            latency_ms=123.4,
            token_usage=TokenUsage(prompt_tokens=100, completion_tokens=40, total_tokens=140),
            estimated_cost_usd=0.0002,
        )

    gen = BugReportGenerator(llm_fn=routed_llm, min_dense_similarity=0.25)
    resp = gen.generate(
        query="refresh issue",
        mode="hybrid",
        evidence=[_evidence(10, 0.032, dense_similarity=0.7)],
    )
    assert resp.status == "ok"
    assert resp.model_used == "gemini/gemini-2.5-flash"
    assert resp.fallback_triggered is True
    assert resp.latency_ms == 123.4
    assert resp.token_usage is not None
    assert resp.token_usage.total_tokens == 140
    assert resp.estimated_cost_usd == 0.0002


def test_generator_rejects_invented_issue_id() -> None:
    def hallucinating_llm(_query: str, _ev: Sequence[RetrievedChunk]) -> BugReportDraft:
        return BugReportDraft(
            summary="Made-up link.",
            likely_root_cause="Guess.",
            suggested_fix="Guess fix.",
            cited_issue_ids=[10, 424242],
        )

    gen = BugReportGenerator(llm_fn=hallucinating_llm, min_hybrid_score=0.015)
    resp = gen.generate(
        query="session error",
        mode="hybrid",
        evidence=[_evidence(10, 0.032)],
    )
    assert resp.status == "abstained"
    assert "424242" in (resp.abstention_reason or "")
    assert resp.cited_issue_ids == []
    assert resp.citations == []
    assert resp.summary is None


def test_generator_abstains_when_model_flags_insufficient_or_omits_citations() -> None:
    def self_abstain_llm(_query: str, _ev: Sequence[RetrievedChunk]) -> BugReportDraft:
        return BugReportDraft(
            summary="",
            likely_root_cause="",
            suggested_fix="",
            cited_issue_ids=[],
            insufficient_evidence=True,
        )

    gen = BugReportGenerator(llm_fn=self_abstain_llm, min_hybrid_score=0.015)
    resp = gen.generate(
        query="unrelated",
        mode="hybrid",
        evidence=[_evidence(10, 0.03)],
    )
    assert resp.status == "abstained"
    assert "insufficient" in (resp.abstention_reason or "").lower()

    def uncited_llm(_query: str, _ev: Sequence[RetrievedChunk]) -> BugReportDraft:
        return BugReportDraft(
            summary="Some summary",
            likely_root_cause="Some cause",
            suggested_fix="Some fix",
            cited_issue_ids=[],
            insufficient_evidence=False,
        )

    gen2 = BugReportGenerator(llm_fn=uncited_llm, min_hybrid_score=0.015)
    resp2 = gen2.generate(
        query="some query",
        mode="hybrid",
        evidence=[_evidence(10, 0.03)],
    )
    assert resp2.status == "abstained"
    assert "no retrieved issue_id" in (resp2.abstention_reason or "").lower()
