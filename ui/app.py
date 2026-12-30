"""Interactive Streamlit demo UI for BugMemory AI.

Provides two tabs that call the FastAPI backend (`API_BASE_URL` env var,
defaulting to ``http://127.0.0.1:8000``):

1. Bug Investigation (``POST /analyze``)
2. Local LoRA Triage (``POST /triage``)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import httpx

DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT_SECONDS = 45.0


@dataclass(frozen=True)
class ApiResult:
    """Normalized HTTP response wrapper for UI rendering and unit testing."""

    ok: bool
    status_code: int | None
    data: dict[str, Any] | None = None
    error: str | None = None
    adapter_unavailable: bool = False


def get_api_base_url() -> str:
    """Return the configured BugMemory API base URL without a trailing slash."""
    raw = os.getenv("API_BASE_URL", DEFAULT_API_BASE_URL).strip()
    return (raw or DEFAULT_API_BASE_URL).rstrip("/")


def parse_labels(raw_labels: str) -> list[str]:
    """Parse a comma-separated labels string into a clean list."""
    return [label.strip() for label in raw_labels.split(",") if label.strip()]


def format_cost_usd(cost: float | None) -> str:
    """Format an estimated LLM cost in USD for the observability footer."""
    if cost is None:
        return "N/A"
    return f"${cost:.6f}"


def check_health(
    base_url: str,
    *,
    client: httpx.Client | None = None,
    timeout: float = 5.0,
) -> ApiResult:
    """Query ``GET /health`` on the BugMemory API."""
    url = f"{base_url.rstrip('/')}/health"
    return _request_json("GET", url, client=client, timeout=timeout)


def run_analyze(
    base_url: str,
    *,
    query: str,
    mode: str = "hybrid",
    top_k: int = 5,
    client: httpx.Client | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> ApiResult:
    """Query ``POST /analyze`` on the BugMemory API."""
    url = f"{base_url.rstrip('/')}/analyze"
    payload = {"query": query, "mode": mode, "top_k": top_k}
    return _request_json("POST", url, json_body=payload, client=client, timeout=timeout)


def run_triage(
    base_url: str,
    *,
    title: str,
    body: str = "",
    labels: list[str] | None = None,
    client: httpx.Client | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> ApiResult:
    """Query ``POST /triage`` on the BugMemory API."""
    url = f"{base_url.rstrip('/')}/triage"
    payload = {"title": title, "body": body, "labels": labels or []}
    return _request_json(
        "POST",
        url,
        json_body=payload,
        client=client,
        timeout=timeout,
        treat_503_as_adapter_missing=True,
    )


def _request_json(
    method: str,
    url: str,
    *,
    json_body: dict[str, Any] | None = None,
    client: httpx.Client | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    treat_503_as_adapter_missing: bool = False,
) -> ApiResult:
    try:
        if client is not None:
            response = client.request(method, url, json=json_body, timeout=timeout)
        else:
            with httpx.Client(timeout=timeout) as session:
                response = session.request(method, url, json=json_body)
    except httpx.HTTPError as exc:
        return ApiResult(
            ok=False,
            status_code=None,
            error=f"Could not reach API at {url}: {exc}",
        )

    if response.status_code == 200:
        try:
            payload = response.json()
        except ValueError as exc:
            return ApiResult(
                ok=False,
                status_code=response.status_code,
                error=f"Invalid JSON returned from API: {exc}",
            )
        return ApiResult(ok=True, status_code=200, data=payload)

    detail = _extract_error_detail(response)
    if treat_503_as_adapter_missing and response.status_code == 503:
        return ApiResult(
            ok=False,
            status_code=503,
            error=detail,
            adapter_unavailable=True,
        )

    return ApiResult(
        ok=False,
        status_code=response.status_code,
        error=f"API error ({response.status_code}): {detail}",
    )


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text.strip() or "Unexpected server error"
    if isinstance(payload, dict) and payload.get("detail"):
        return str(payload["detail"])
    return response.text.strip() or "Unexpected server error"


def _render_sidebar(st: Any, base_url: str) -> None:
    with st.sidebar:
        st.header("System Status")
        st.caption(f"API: `{base_url}`")
        health = check_health(base_url)
        if health.ok and health.data:
            st.success("API Online")
            st.metric("Indexed Issues (SQLite)", health.data.get("db_issues", 0))
            chroma_status = "Ready" if health.data.get("chroma_ready") else "Not ready"
            bm25_status = "Ready" if health.data.get("bm25_ready") else "Not ready"
            st.write(f"**ChromaDB:** {chroma_status}")
            st.write(f"**BM25 Index:** {bm25_status}")
        else:
            st.error("API Unreachable")
            if health.error:
                st.caption(health.error)

        st.divider()
        st.markdown(
            "**BugMemory AI** combines Hybrid RAG (BM25 + ChromaDB + RRF), "
            "citation validation, LiteLLM routing, Langfuse tracing, and local "
            "MLX LoRA bug triage."
        )


def _render_analysis_result(st: Any, data: dict[str, Any]) -> None:
    status = data.get("status", "unknown")

    if status == "abstained":
        reason = data.get("abstention_reason") or "Insufficient grounded evidence."
        st.warning(f"**Abstained — No LLM Diagnosis Returned**\n\n{reason}")
    else:
        st.subheader("Diagnosis")
        with st.container(border=True):
            st.markdown("**Summary**")
            st.write(data.get("summary") or "—")

            st.markdown("**Likely Root Cause**")
            st.write(data.get("likely_root_cause") or "—")

            st.markdown("**Suggested Fix**")
            st.write(data.get("suggested_fix") or "—")

            citations = data.get("citations") or []
            st.markdown("**Verified Citations**")
            if citations:
                links = [
                    f"[Issue #{c.get('issue_id')}]({c.get('url')})"
                    for c in citations
                    if c.get("url")
                ]
                st.markdown(" · ".join(links))
            else:
                st.caption("No citations attached.")

    evidence = data.get("evidence") or []
    with st.expander(f"Retrieved Evidence ({len(evidence)} chunks)", expanded=False):
        if not evidence:
            st.caption("No evidence chunks returned.")
        for idx, item in enumerate(evidence, start=1):
            chunk = item.get("chunk") or {}
            title = chunk.get("title") or "Untitled issue"
            issue_id = chunk.get("issue_id", "?")
            issue_number = chunk.get("issue_number", "?")
            source_type = chunk.get("source_type", "issue")
            url = chunk.get("url")
            score = item.get("score")
            dense_sim = item.get("dense_similarity")
            kw_rank = item.get("keyword_rank")
            dense_rank = item.get("dense_rank")

            score_parts = []
            if score is not None:
                score_parts.append(f"Score ({item.get('mode', 'hybrid')}): `{score:.4f}`")
            if dense_sim is not None:
                score_parts.append(f"Dense similarity: `{dense_sim:.4f}`")
            if kw_rank is not None:
                score_parts.append(f"BM25 rank: `#{kw_rank}`")
            if dense_rank is not None:
                score_parts.append(f"Dense rank: `#{dense_rank}`")

            header = f"{idx}. [#{issue_number} — {title}]({url})" if url else f"{idx}. #{issue_number} — {title}"
            st.markdown(header)
            st.caption(f"Issue ID `{issue_id}` · Source: `{source_type}` · " + " · ".join(score_parts))
            st.text(chunk.get("text") or "")
            if idx < len(evidence):
                st.divider()

    st.subheader("Observability")
    token_usage = data.get("token_usage") or {}
    latency_ms = data.get("latency_ms")
    total_tokens = token_usage.get("total_tokens")
    prompt_tokens = token_usage.get("prompt_tokens", 0)
    completion_tokens = token_usage.get("completion_tokens", 0)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Model", data.get("model_used") or "None (abstained)")
    col2.metric("Fallback Triggered", "Yes" if data.get("fallback_triggered") else "No")
    col3.metric("Latency", f"{latency_ms:.1f} ms" if latency_ms is not None else "N/A")
    col4.metric(
        "Tokens",
        str(total_tokens) if total_tokens is not None else "0",
        help=f"Prompt: {prompt_tokens}, Completion: {completion_tokens}",
    )
    col5.metric("Est. Cost", format_cost_usd(data.get("estimated_cost_usd")))


def _render_bug_investigation_tab(st: Any, base_url: str) -> None:
    st.markdown(
        "Investigate a bug report against indexed GitHub issues using BM25, "
        "dense ChromaDB embeddings, or Reciprocal Rank Fusion (`hybrid`)."
    )

    with st.form("analyze_form"):
        query = st.text_area(
            "Bug report or question",
            placeholder="e.g., SQLModel Field(default_factory=...) raises validation error with optional relationship",
            height=110,
        )
        col_mode, col_k = st.columns([2, 1])
        with col_mode:
            mode = st.selectbox(
                "Retrieval mode",
                options=["hybrid", "dense", "keyword"],
                index=0,
            )
        with col_k:
            top_k = st.slider("Top-K chunks", min_value=1, max_value=20, value=5)
        submitted = st.form_submit_button("Investigate Bug", type="primary")

    if submitted:
        if not query.strip():
            st.warning("Please enter a bug description or question.")
            return
        with st.spinner("Retrieving evidence and generating citation-verified diagnosis..."):
            result = run_analyze(base_url, query=query.strip(), mode=mode, top_k=top_k)
        if not result.ok or result.data is None:
            st.error(result.error or "Investigation failed.")
            return
        _render_analysis_result(st, result.data)


def _render_triage_tab(st: Any, base_url: str) -> None:
    st.markdown(
        "Classify a GitHub issue into **category** and **severity** using the "
        "locally fine-tuned **Qwen2.5-1.5B MLX LoRA** adapter."
    )

    with st.form("triage_form"):
        title = st.text_input(
            "Issue title",
            placeholder="e.g., AsyncSession throws MissingGreenlet when accessing relationship",
        )
        body = st.text_area(
            "Issue body",
            placeholder="Paste reproduction steps, stack trace, or context (optional)...",
            height=140,
        )
        raw_labels = st.text_input(
            "Labels (comma-separated, optional)",
            placeholder="bug, async",
        )
        submitted = st.form_submit_button("Run Local Triage", type="primary")

    if submitted:
        if not title.strip():
            st.warning("Please enter an issue title.")
            return
        labels = parse_labels(raw_labels)
        with st.spinner("Running local LoRA triage inference..."):
            result = run_triage(base_url, title=title.strip(), body=body.strip(), labels=labels)

        if result.adapter_unavailable:
            st.info(
                "**Local MLX LoRA adapter is not available in this environment.**\n\n"
                "MLX requires Apple Silicon (`macOS arm64`) and trained weights under "
                "`adapters/triage_lora/`. When running inside Linux/Docker, this tab "
                "remains safely disabled while `/analyze` continues to work normally."
            )
            if result.error:
                st.caption(f"Backend detail: {result.error}")
            return

        if not result.ok or result.data is None:
            st.error(result.error or "Triage request failed.")
            return

        st.subheader("Triage Prediction")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Category", result.data.get("category", "unknown"))
        col2.metric("Severity", result.data.get("severity", "unknown"))
        col3.metric("Model", result.data.get("model_used", "unknown"))
        latency_ms = result.data.get("latency_ms")
        col4.metric("Latency", f"{latency_ms:.1f} ms" if latency_ms is not None else "N/A")


def main() -> None:
    """Render the Streamlit application."""
    import streamlit as st

    st.set_page_config(
        page_title="BugMemory AI",
        page_icon="🐞",
        layout="wide",
    )

    base_url = get_api_base_url()
    _render_sidebar(st, base_url)

    st.title("🐞 BugMemory AI")
    st.caption(
        "Citation-verified bug investigation and local LoRA triage backed by FastAPI."
    )

    tab_investigate, tab_triage = st.tabs(
        ["🔍 Bug Investigation", "🏷️ Local LoRA Triage"]
    )
    with tab_investigate:
        _render_bug_investigation_tab(st, base_url)
    with tab_triage:
        _render_triage_tab(st, base_url)


if __name__ == "__main__":
    main()
