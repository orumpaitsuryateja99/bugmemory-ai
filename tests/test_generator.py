"""Offline unit tests for structured generation, citation validation, and abstention."""

from collections.abc import Sequence

from bugmemory.generator import BugReportGenerator, validate_citations
from bugmemory.schemas import BugReportDraft, Chunk, RetrievedChunk


def _evidence(issue_id: int, score: float, mode: str = "hybrid") -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=f"issue-{issue_id}-0",
            issue_id=issue_id,
            issue_number=issue_id,
            source_type="issue",
            comment_id=None,
            url=f"https://github.com/fastapi/sqlmodel/issues/{issue_id}",
            title=f"Issue {issue_id}",
            text=f"Evidence text for issue {issue_id}",
        ),
        score=score,
        mode=mode,  # type: ignore[arg-type]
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
        min_dense_score=0.4,
        min_hybrid_score=0.02,
    )

    empty_resp = gen.generate(query="anything", mode="hybrid", evidence=[])
    assert empty_resp.status == "abstained"
    assert called is False

    weak_resp = gen.generate(
        query="weak match",
        mode="hybrid",
        evidence=[_evidence(10, 0.005)],
    )
    assert weak_resp.status == "abstained"
    assert "below" in (weak_resp.abstention_reason or "")
    assert called is False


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
