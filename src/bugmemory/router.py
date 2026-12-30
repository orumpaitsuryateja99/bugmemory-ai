"""LiteLLM model router with automatic retries, fallbacks, and cost/latency metadata."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from typing import Any

import litellm
from litellm import Router

# Drop provider-unsupported parameters (e.g., temperature on Gemini 3.5 Flash Lite)
litellm.drop_params = True

from bugmemory.config import Settings
from bugmemory.schemas import (
    BugReportDraft,
    LLMCallResult,
    RetrievedChunk,
    TokenUsage,
)

PRIMARY_GROUP = "bugmemory-primary"

SYSTEM_INSTRUCTION = (
    "You are BugMemory AI, a strict evidence-grounded bug investigation assistant. "
    "Use ONLY the provided GitHub issue and comment evidence to answer the query. "
    "Every claim must be supported by one or more cited_issue_ids drawn strictly from "
    "the supplied evidence blocks. Never invent issue IDs. If the evidence is weak, "
    "unrelated, or insufficient to answer the query, set insufficient_evidence=true "
    "and leave cited_issue_ids empty."
)


class LLMRouterError(RuntimeError):
    """Raised when all primary and fallback LLM deployments fail."""


def format_evidence_prompt(query: str, evidence: Sequence[RetrievedChunk]) -> str:
    """Render the query and retrieved chunks into a grounded user prompt."""
    blocks = []
    for idx, item in enumerate(evidence, start=1):
        c = item.chunk
        sim_part = (
            f" | dense_similarity={item.dense_similarity:.4f}"
            if item.dense_similarity is not None
            else ""
        )
        blocks.append(
            f"[Evidence {idx}] issue_id={c.issue_id} | issue_number={c.issue_number} "
            f"| chunk_id={c.chunk_id} | url={c.url} | score={item.score:.4f}{sim_part}\n"
            f"{c.text}"
        )
    evidence_text = "\n\n---\n\n".join(blocks)
    return (
        f"User Query:\n{query}\n\n"
        f"Retrieved Evidence:\n{evidence_text}\n\n"
        "Respond strictly matching the JSON schema."
    )


def _strip_provider_prefix(model: str) -> str:
    """Normalize provider-prefixed names like 'gemini/foo' to 'foo' for comparison."""
    return model.split("/", 1)[1] if "/" in model else model


def _is_primary_model(model_used: str, primary_model: str) -> bool:
    if model_used == primary_model:
        return True
    return _strip_provider_prefix(model_used) == _strip_provider_prefix(primary_model)


def _extract_usage(response: Any) -> TokenUsage:
    raw_usage = getattr(response, "usage", None)
    if raw_usage is None and isinstance(response, dict):
        raw_usage = response.get("usage")
    if raw_usage is None:
        return TokenUsage()

    if isinstance(raw_usage, dict):
        prompt = int(raw_usage.get("prompt_tokens") or 0)
        completion = int(raw_usage.get("completion_tokens") or 0)
        total = int(raw_usage.get("total_tokens") or (prompt + completion))
    else:
        prompt = int(getattr(raw_usage, "prompt_tokens", 0) or 0)
        completion = int(getattr(raw_usage, "completion_tokens", 0) or 0)
        total = int(getattr(raw_usage, "total_tokens", 0) or (prompt + completion))
    return TokenUsage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total)


def _extract_content(response: Any) -> str:
    choices = getattr(response, "choices", None)
    if choices is None and isinstance(response, dict):
        choices = response.get("choices")
    if not choices:
        raise LLMRouterError("LLM response contained no choices.")

    first = choices[0]
    message = getattr(first, "message", None)
    if message is None and isinstance(first, dict):
        message = first.get("message")
    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content")
    if content is None:
        raise LLMRouterError("LLM response message contained no content.")
    if isinstance(content, str):
        return content
    return str(content)


def _extract_model_used(response: Any, fallback_default: str) -> str:
    model = getattr(response, "model", None)
    if model is None and isinstance(response, dict):
        model = response.get("model")
    if isinstance(model, str) and model.strip():
        return model.strip()
    return fallback_default


def _estimate_cost(response: Any) -> float | None:
    try:
        cost = litellm.completion_cost(completion_response=response)
        if cost is None:
            return None
        return max(0.0, float(cost))
    except Exception:
        return None


def _api_key_for_model(model: str, gemini_api_key: str | None) -> str | None:
    """Resolve provider API key from settings/env for a LiteLLM model string."""
    if model.startswith("gemini/") or model.startswith("google/"):
        return gemini_api_key or os.environ.get("GEMINI_API_KEY")
    if model.startswith("openai/"):
        return os.environ.get("OPENAI_API_KEY")
    if model.startswith("anthropic/"):
        return os.environ.get("ANTHROPIC_API_KEY")
    return None


def build_litellm_router(
    *,
    primary_model: str,
    fallback_models: Sequence[str] = (),
    num_retries: int = 2,
    timeout_seconds: float = 30.0,
    gemini_api_key: str | None = None,
) -> Router:
    """Construct a `litellm.Router` with bounded retries and ordered fallbacks."""
    model_list: list[dict[str, Any]] = []

    primary_params: dict[str, Any] = {"model": primary_model}
    primary_key = _api_key_for_model(primary_model, gemini_api_key)
    if primary_key:
        primary_params["api_key"] = primary_key
    model_list.append({"model_name": PRIMARY_GROUP, "litellm_params": primary_params})

    fallback_groups: list[str] = []
    for idx, fb_model in enumerate(fallback_models):
        if not fb_model or fb_model == primary_model:
            continue
        group_name = f"bugmemory-fallback-{idx}"
        fb_params: dict[str, Any] = {"model": fb_model}
        fb_key = _api_key_for_model(fb_model, gemini_api_key)
        if fb_key:
            fb_params["api_key"] = fb_key
        model_list.append({"model_name": group_name, "litellm_params": fb_params})
        fallback_groups.append(group_name)

    fallbacks = [{PRIMARY_GROUP: fallback_groups}] if fallback_groups else []
    litellm.drop_params = True
    return Router(
        model_list=model_list,
        fallbacks=fallbacks,
        num_retries=num_retries,
        timeout=timeout_seconds,
    )


class LLMRouter:
    """Executes structured BugReportDraft completions through `litellm.Router`."""

    def __init__(
        self,
        *,
        router: Any,
        primary_model: str,
        model_alias: str = PRIMARY_GROUP,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._router = router
        self.primary_model = primary_model
        self.model_alias = model_alias
        self.timeout_seconds = timeout_seconds

    @classmethod
    def from_settings(cls, settings: Settings) -> "LLMRouter":
        """Build an `LLMRouter` from runtime `Settings`."""
        router = build_litellm_router(
            primary_model=settings.llm_primary_model,
            fallback_models=settings.llm_fallback_models,
            num_retries=settings.llm_num_retries,
            timeout_seconds=settings.llm_timeout_seconds,
            gemini_api_key=settings.gemini_api_key,
        )
        return cls(
            router=router,
            primary_model=settings.llm_primary_model,
            model_alias=PRIMARY_GROUP,
            timeout_seconds=settings.llm_timeout_seconds,
        )

    def __call__(self, query: str, evidence: Sequence[RetrievedChunk]) -> LLMCallResult:
        return self.complete_structured(query, evidence)

    def complete_structured(
        self,
        query: str,
        evidence: Sequence[RetrievedChunk],
    ) -> LLMCallResult:
        """Call the routed primary/fallback model and return parsed draft + metadata."""
        messages = [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": format_evidence_prompt(query, evidence)},
        ]

        start = time.perf_counter()
        try:
            response = self._router.completion(
                model=self.model_alias,
                messages=messages,
                response_format=BugReportDraft,
                temperature=0.0,
                timeout=self.timeout_seconds,
            )
        except Exception as exc:
            raise LLMRouterError(f"LLM routing failed: {exc}") from exc
        latency_ms = max(0.0, (time.perf_counter() - start) * 1000.0)

        raw_content = _extract_content(response)
        draft = BugReportDraft.model_validate_json(raw_content)
        model_used = _extract_model_used(response, self.primary_model)
        fallback_triggered = not _is_primary_model(model_used, self.primary_model)

        return LLMCallResult(
            draft=draft,
            model_used=model_used,
            fallback_triggered=fallback_triggered,
            latency_ms=latency_ms,
            token_usage=_extract_usage(response),
            estimated_cost_usd=_estimate_cost(response),
        )
