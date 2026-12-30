"""Unit tests for the Streamlit UI API client helpers in `ui/app.py`."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import httpx
import pytest

_UI_APP_PATH = Path(__file__).resolve().parent.parent / "ui" / "app.py"


def _load_ui_module():
    spec = importlib.util.spec_from_file_location("bugmemory_ui_app", _UI_APP_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ui_app = _load_ui_module()


def test_get_api_base_url_defaults_and_strips_slash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("API_BASE_URL", raising=False)
    assert ui_app.get_api_base_url() == "http://127.0.0.1:8000"

    monkeypatch.setenv("API_BASE_URL", "http://api:8000/")
    assert ui_app.get_api_base_url() == "http://api:8000"


def test_parse_labels_and_format_cost() -> None:
    assert ui_app.parse_labels(" bug, async , , ") == ["bug", "async"]
    assert ui_app.format_cost_usd(None) == "N/A"
    assert ui_app.format_cost_usd(0.0001234) == "$0.000123"


def test_check_health_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/health"
        return httpx.Response(
            200,
            json={"status": "ok", "db_issues": 42, "chroma_ready": True, "bm25_ready": True},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = ui_app.check_health("http://testserver", client=client)

    assert result.ok is True
    assert result.status_code == 200
    assert result.data is not None
    assert result.data["db_issues"] == 42


def test_run_analyze_sends_expected_payload() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["body"] = request.read().decode("utf-8")
        return httpx.Response(
            200,
            json={
                "status": "abstained",
                "mode": "hybrid",
                "query": "unrelated query",
                "abstention_reason": "Low dense similarity",
                "evidence": [],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = ui_app.run_analyze(
            "http://testserver",
            query="unrelated query",
            mode="hybrid",
            top_k=5,
            client=client,
        )

    assert captured["path"] == "/analyze"
    assert '"mode":"hybrid"' in str(captured["body"])
    assert result.ok is True
    assert result.data is not None
    assert result.data["status"] == "abstained"


def test_run_triage_handles_503_adapter_missing() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/triage"
        return httpx.Response(503, json={"detail": "LoRA adapter not found"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = ui_app.run_triage(
            "http://testserver",
            title="Async error",
            body="MissingGreenlet",
            labels=["bug"],
            client=client,
        )

    assert result.ok is False
    assert result.status_code == 503
    assert result.adapter_unavailable is True
    assert result.error == "LoRA adapter not found"


def test_run_triage_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/triage"
        return httpx.Response(
            200,
            json={
                "category": "queries_async",
                "severity": "high",
                "model_used": "qwen2.5-1.5b+lora",
                "latency_ms": 612.5,
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = ui_app.run_triage(
            "http://testserver",
            title="Async error",
            body="MissingGreenlet",
            client=client,
        )

    assert result.ok is True
    assert result.adapter_unavailable is False
    assert result.data is not None
    assert result.data["category"] == "queries_async"
