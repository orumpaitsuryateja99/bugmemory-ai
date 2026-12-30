"""Optional Langfuse v3+ observability using `get_client` and `start_as_current_observation`.

When `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are unset, tracing is a
zero-overhead no-op so offline tests and CI runs never require network access.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any, Literal

from bugmemory.config import Settings
from bugmemory.schemas import AnalysisResponse, RetrievedChunk

ObservationType = Literal["span", "generation"]


class _NoOpObservation:
    """Safe stand-in observation used when Langfuse is disabled."""

    def update(self, **_kwargs: Any) -> None:
        return None


def summarize_evidence_for_trace(evidence: Sequence[RetrievedChunk]) -> list[dict[str, Any]]:
    """Convert retrieved chunks into compact, JSON-serializable trace metadata."""
    return [
        {
            "chunk_id": item.chunk.chunk_id,
            "issue_id": item.chunk.issue_id,
            "mode": item.mode,
            "score": round(item.score, 6),
            "dense_similarity": (
                round(item.dense_similarity, 6)
                if item.dense_similarity is not None
                else None
            ),
            "keyword_rank": item.keyword_rank,
            "dense_rank": item.dense_rank,
        }
        for item in evidence
    ]


class ObservabilityClient:
    """Thin wrapper over the modern Langfuse Python SDK with safe offline no-op mode."""

    def __init__(self, *, client: Any | None = None, enabled: bool = False) -> None:
        self._client = client
        self.enabled = enabled and client is not None

    @classmethod
    def from_settings(cls, settings: Settings) -> "ObservabilityClient":
        """Enable Langfuse only when both public and secret keys are configured."""
        public_key = (settings.langfuse_public_key or "").strip()
        secret_key = (settings.langfuse_secret_key or "").strip()
        if not public_key or not secret_key:
            return cls(client=None, enabled=False)

        os.environ.setdefault("LANGFUSE_PUBLIC_KEY", public_key)
        os.environ.setdefault("LANGFUSE_SECRET_KEY", secret_key)
        if settings.langfuse_host:
            os.environ.setdefault("LANGFUSE_HOST", settings.langfuse_host)

        from langfuse import get_client

        return cls(client=get_client(), enabled=True)

    @contextmanager
    def observe(
        self,
        *,
        name: str,
        as_type: ObservationType = "span",
        input_data: Any | None = None,
        metadata: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> Iterator[Any]:
        """Open a Langfuse observation span/generation, or yield a no-op handle."""
        if not self.enabled or self._client is None:
            yield _NoOpObservation()
            return

        kwargs: dict[str, Any] = {"name": name, "as_type": as_type}
        if input_data is not None:
            kwargs["input"] = input_data
        if metadata is not None:
            kwargs["metadata"] = metadata
        if model is not None:
            kwargs["model"] = model

        with self._client.start_as_current_observation(**kwargs) as observation:
            yield observation

    @staticmethod
    def safe_update(observation: Any, **kwargs: Any) -> None:
        """Update an observation without allowing telemetry errors to fail requests."""
        try:
            observation.update(**kwargs)
        except Exception:
            return None

    def record_analysis_outcome(
        self,
        observation: Any,
        response: AnalysisResponse,
    ) -> None:
        """Record final citations, abstention status, and routing metadata on a trace."""
        usage_details: dict[str, int] | None = None
        if response.token_usage is not None:
            usage_details = {
                "input": response.token_usage.prompt_tokens,
                "output": response.token_usage.completion_tokens,
                "total": response.token_usage.total_tokens,
            }
        cost_details: dict[str, float] | None = None
        if response.estimated_cost_usd is not None:
            cost_details = {"total": response.estimated_cost_usd}

        update_kwargs: dict[str, Any] = {
            "output": {
                "status": response.status,
                "abstention_reason": response.abstention_reason,
                "cited_issue_ids": response.cited_issue_ids,
                "citations": [c.model_dump() for c in response.citations],
            },
            "metadata": {
                "mode": response.mode,
                "model_used": response.model_used,
                "fallback_triggered": response.fallback_triggered,
                "latency_ms": response.latency_ms,
                "evidence_count": len(response.evidence),
            },
        }
        if usage_details is not None:
            update_kwargs["usage_details"] = usage_details
        if cost_details is not None:
            update_kwargs["cost_details"] = cost_details
        self.safe_update(observation, **update_kwargs)
