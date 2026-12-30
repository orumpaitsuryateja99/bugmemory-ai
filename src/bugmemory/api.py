"""FastAPI service exposing BugMemory AI health, issue lookup, and `/analyze`."""

from fastapi import FastAPI, HTTPException, status

from bugmemory.config import Settings
from bugmemory.db import connect, count_issues, get_issue
from bugmemory.generator import BugReportGenerator
from bugmemory.observability import ObservabilityClient, summarize_evidence_for_trace
from bugmemory.retriever import HybridRetriever
from bugmemory.router import LLMRouterError
from bugmemory.schemas import AnalysisResponse, AnalyzeRequest, HealthResponse, Issue


def create_app(
    *,
    settings: Settings | None = None,
    retriever: HybridRetriever | None = None,
    generator: BugReportGenerator | None = None,
    observability: ObservabilityClient | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application with injectable dependencies."""
    cfg = settings or Settings()
    active_retriever = retriever
    active_generator = generator
    active_observability = observability or ObservabilityClient.from_settings(cfg)

    def _get_retriever() -> HybridRetriever:
        nonlocal active_retriever
        if active_retriever is None:
            active_retriever = HybridRetriever.from_settings(cfg)
        return active_retriever

    def _get_generator() -> BugReportGenerator:
        nonlocal active_generator
        if active_generator is None:
            active_generator = BugReportGenerator.from_settings(
                cfg,
                observability=active_observability,
            )
        return active_generator

    app = FastAPI(
        title="BugMemory AI",
        version="0.3.0",
        description="Hybrid retrieval, LiteLLM routing, and citation-validated bug investigation API.",
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        db_issues = 0
        if cfg.db_path.exists():
            conn = connect(cfg.db_path)
            try:
                db_issues = count_issues(conn)
            finally:
                conn.close()

        ret = _get_retriever()
        return HealthResponse(
            status="ok",
            db_issues=db_issues,
            chroma_ready=ret.chroma_ready,
            bm25_ready=ret.bm25_ready,
        )

    @app.get("/issues/{issue_id}", response_model=Issue)
    def read_issue(issue_id: int) -> Issue:
        if not cfg.db_path.exists():
            raise HTTPException(status_code=404, detail=f"Issue {issue_id} not found")
        conn = connect(cfg.db_path)
        try:
            issue = get_issue(conn, issue_id)
        finally:
            conn.close()
        if issue is None:
            raise HTTPException(status_code=404, detail=f"Issue {issue_id} not found")
        return issue

    @app.post("/analyze", response_model=AnalysisResponse)
    def analyze(request: AnalyzeRequest) -> AnalysisResponse:
        ret = _get_retriever()
        gen = _get_generator()

        with active_observability.observe(
            name="bugmemory.analyze",
            as_type="span",
            input_data={
                "query": request.query,
                "mode": request.mode,
                "top_k": request.top_k,
            },
        ) as root_span:
            with active_observability.observe(
                name="bugmemory.retrieve",
                as_type="span",
                input_data={
                    "query": request.query,
                    "mode": request.mode,
                    "top_k": request.top_k,
                },
            ) as ret_span:
                evidence = ret.retrieve(
                    request.query,
                    mode=request.mode,
                    top_k=request.top_k,
                )
                active_observability.safe_update(
                    ret_span,
                    output=summarize_evidence_for_trace(evidence),
                    metadata={"chunk_count": len(evidence)},
                )

            try:
                response = gen.generate(
                    query=request.query,
                    mode=request.mode,
                    evidence=evidence,
                )
            except (LLMRouterError, RuntimeError, TimeoutError) as exc:
                active_observability.safe_update(
                    root_span,
                    output={"status": "error", "detail": str(exc)},
                )
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Upstream LLM request failed: {exc}",
                ) from exc

            active_observability.record_analysis_outcome(root_span, response)
            return response

    return app


app = create_app()
