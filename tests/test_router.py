"""Offline unit tests for LiteLLM routing and automatic 503 failover."""

from types import SimpleNamespace
from unittest.mock import patch

import litellm
import pytest

from bugmemory.router import LLMRouter, LLMRouterError, build_litellm_router
from bugmemory.schemas import BugReportDraft, Chunk, RetrievedChunk


def _evidence() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id="issue-10-0",
                issue_id=10,
                issue_number=10,
                source_type="issue",
                url="https://github.com/fastapi/sqlmodel/issues/10",
                title="Refresh error",
                text="Session refresh fails after rollback.",
            ),
            score=0.032,
            mode="hybrid",
            dense_similarity=0.81,
        )
    ]


def _fake_response(model: str, issue_id: int = 10) -> SimpleNamespace:
    draft = BugReportDraft(
        summary="Session expired after rollback.",
        likely_root_cause="InvalidRequestError on refresh.",
        suggested_fix="Commit or re-query.",
        cited_issue_ids=[issue_id],
    )
    return SimpleNamespace(
        model=model,
        choices=[SimpleNamespace(message=SimpleNamespace(content=draft.model_dump_json()))],
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30, total_tokens=150),
    )


def test_router_primary_success_sets_fallback_false() -> None:
    class _FakeInnerRouter:
        def completion(self, **_kwargs):
            return _fake_response("gemini/gemini-3.5-flash-lite")

    router = LLMRouter(
        router=_FakeInnerRouter(),
        primary_model="gemini/gemini-3.5-flash-lite",
    )
    with patch("bugmemory.router.litellm.completion_cost", return_value=0.00012):
        result = router.complete_structured("refresh error", _evidence())

    assert result.model_used == "gemini/gemini-3.5-flash-lite"
    assert result.fallback_triggered is False
    assert result.latency_ms >= 0.0
    assert result.token_usage.prompt_tokens == 120
    assert result.token_usage.completion_tokens == 30
    assert result.token_usage.total_tokens == 150
    assert result.estimated_cost_usd == pytest.approx(0.00012)
    assert result.draft.cited_issue_ids == [10]


def test_litellm_router_fails_over_to_fallback_on_503() -> None:
    calls: list[str] = []

    def _fake_completion(*, model: str, **_kwargs):
        calls.append(model)
        if model == "gemini/gemini-3.5-flash-lite":
            raise litellm.exceptions.ServiceUnavailableError(
                message="503 Service Unavailable",
                llm_provider="gemini",
                model=model,
            )
        return _fake_response(model)

    inner = build_litellm_router(
        primary_model="gemini/gemini-3.5-flash-lite",
        fallback_models=["gemini/gemini-3.5-flash"],
        num_retries=0,
        timeout_seconds=10.0,
        gemini_api_key="test-key",
    )
    assert litellm.drop_params is True
    router = LLMRouter(
        router=inner,
        primary_model="gemini/gemini-3.5-flash-lite",
        timeout_seconds=10.0,
    )

    with (
        patch("litellm.completion", side_effect=_fake_completion),
        patch("bugmemory.router.litellm.completion_cost", return_value=0.0003),
    ):
        result = router.complete_structured("refresh error", _evidence())

    assert calls[0] == "gemini/gemini-3.5-flash-lite"
    assert "gemini/gemini-3.5-flash" in calls
    assert result.model_used == "gemini/gemini-3.5-flash"
    assert result.fallback_triggered is True
    assert result.latency_ms >= 0.0
    assert result.token_usage.total_tokens == 150
    assert result.estimated_cost_usd == pytest.approx(0.0003)


def test_router_wraps_exhausted_failures_in_router_error() -> None:
    class _AlwaysFailRouter:
        def completion(self, **_kwargs):
            raise RuntimeError("boom")

    router = LLMRouter(
        router=_AlwaysFailRouter(),
        primary_model="gemini/gemini-3.5-flash-lite",
    )
    with pytest.raises(LLMRouterError, match="boom"):
        router.complete_structured("refresh error", _evidence())
