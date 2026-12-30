"""Offline unit tests for optional Langfuse v3+ observability wrapper."""

from contextlib import contextmanager
from typing import Any

from bugmemory.config import Settings
from bugmemory.observability import ObservabilityClient, summarize_evidence_for_trace
from bugmemory.schemas import AnalysisResponse, Chunk, Citation, RetrievedChunk, TokenUsage


def test_observability_disabled_when_keys_missing() -> None:
    settings = Settings(langfuse_public_key=None, langfuse_secret_key=None)
    obs = ObservabilityClient.from_settings(settings)
    assert obs.enabled is False

    with obs.observe(name="bugmemory.analyze", as_type="span", input_data={"q": "x"}) as span:
        obs.safe_update(span, output={"ok": True})


def test_observability_uses_start_as_current_observation() -> None:
    recorded_calls: list[dict[str, Any]] = []
    recorded_updates: list[dict[str, Any]] = []

    class _FakeObservation:
        def update(self, **kwargs: Any) -> None:
            recorded_updates.append(kwargs)

    class _FakeLangfuseClient:
        @contextmanager
        def start_as_current_observation(self, **kwargs: Any):
            recorded_calls.append(kwargs)
            yield _FakeObservation()

    obs = ObservabilityClient(client=_FakeLangfuseClient(), enabled=True)
    chunk = RetrievedChunk(
        chunk=Chunk(
            chunk_id="issue-5-0",
            issue_id=5,
            issue_number=5,
            source_type="issue",
            url="https://github.com/fastapi/sqlmodel/issues/5",
            title="Bug 5",
            text="Details",
        ),
        score=0.031,
        mode="hybrid",
        dense_similarity=0.77,
    )

    with obs.observe(name="bugmemory.analyze", as_type="span", input_data={"query": "bug"}) as root:
        obs.safe_update(root, output=summarize_evidence_for_trace([chunk]))
        with obs.observe(name="bugmemory.generate", as_type="generation", model="gemini/gemini-2.5-flash"):
            pass
        obs.record_analysis_outcome(
            root,
            AnalysisResponse(
                status="ok",
                mode="hybrid",
                query="bug",
                cited_issue_ids=[5],
                citations=[Citation(issue_id=5, url=chunk.chunk.url, chunk_id="issue-5-0")],
                evidence=[chunk],
                model_used="gemini/gemini-2.5-flash",
                fallback_triggered=True,
                latency_ms=55.0,
                token_usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                estimated_cost_usd=0.0001,
            ),
        )

    assert recorded_calls[0]["name"] == "bugmemory.analyze"
    assert recorded_calls[0]["as_type"] == "span"
    assert recorded_calls[1]["name"] == "bugmemory.generate"
    assert recorded_calls[1]["as_type"] == "generation"
    assert recorded_updates[0]["output"][0]["dense_similarity"] == 0.77
    assert recorded_updates[1]["metadata"]["fallback_triggered"] is True
    assert recorded_updates[1]["output"]["cited_issue_ids"] == [5]
    assert recorded_updates[1]["usage_details"]["total"] == 15
    assert recorded_updates[1]["cost_details"]["total"] == 0.0001
