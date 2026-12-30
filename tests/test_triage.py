"""Offline unit tests for triage dataset generation, MLflow logging, and POST /triage."""

from datetime import datetime, timezone
import json
from pathlib import Path

from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient

from bugmemory.api import create_app
from bugmemory.config import Settings
from bugmemory.db import connect, init_db, upsert_issues
from bugmemory.schemas import Issue, TriagePrediction, TriageRequest, TriageResponse
from bugmemory.triage_data import (
    CATEGORIES,
    build_jsonl_example,
    classify_issue,
    export_triage_dataset,
    stratified_split,
)
from bugmemory.triage_train import (
    compute_macro_f1,
    evaluate_predictions,
    format_comparison_markdown,
    log_triage_run_to_mlflow,
    parse_triage_json,
)


def _make_issue(
    issue_id: int,
    title: str,
    body: str = "",
    labels: list[str] | None = None,
    comments_count: int = 0,
) -> Issue:
    now = datetime(2025, 1, 1, tzinfo=timezone.utc)
    return Issue(
        id=issue_id,
        repo="fastapi/sqlmodel",
        number=issue_id,
        title=title,
        body=body,
        state="closed",
        labels=labels or [],
        author="tester",
        created_at=now,
        updated_at=now,
        closed_at=now,
        url=f"https://github.com/fastapi/sqlmodel/issues/{issue_id}",
        comments_count=comments_count,
        comments=[],
    )


def _synthetic_issues() -> list[Issue]:
    items = [
        ("Delete cascade not working in Relationship", "foreign key back_populates", ["bug"]),
        ("Pydantic Field(alias='') fails validation", "annotated validator error", ["bug"]),
        ("Alembic migration skips sa_column primary key", "create_all constraint", ["investigate"]),
        ("AsyncSession exec() returns wrong scalars on union", "rollback after commit", ["question"]),
        ("Add overload typing hint for mypy", "typing support", ["feature"]),
        ("Update docs for tutorial", "documentation typo", ["docs"]),
    ]
    issues: list[Issue] = []
    idx = 1
    for _ in range(5):
        for title, body, labels in items:
            issues.append(
                _make_issue(
                    idx,
                    f"{title} #{idx}",
                    body,
                    labels=labels,
                    comments_count=(idx % 4) * 5,
                )
            )
            idx += 1
    return issues


def test_classify_issue_deterministic_categories_and_severities() -> None:
    rel = classify_issue(_make_issue(1, "Relationship cascade issue", labels=["bug"]))
    assert rel.category == "relationships"
    assert rel.severity == "high"

    mig = classify_issue(_make_issue(2, "Alembic migration missing primary key constraint"))
    assert mig.category == "migrations_schema"
    assert mig.severity == "medium"

    qa = classify_issue(_make_issue(3, "AsyncSession rollback fails to refresh", comments_count=16))
    assert qa.category == "queries_async"
    assert qa.severity == "high"

    val = classify_issue(_make_issue(4, "Pydantic Field(alias='') validation"))
    assert val.category == "validation"

    other = classify_issue(_make_issue(5, "Add docs example", labels=["docs"]))
    assert other.category == "typing_other"
    assert other.severity == "low"


def test_stratified_split_and_jsonl_export(tmp_path: Path) -> None:
    issues = _synthetic_issues()
    labeled = [(issue, classify_issue(issue)) for issue in issues]

    train_a, valid_a, test_a = stratified_split(labeled, seed=42)
    train_b, valid_b, test_b = stratified_split(labeled, seed=42)

    assert [i.id for i, _ in train_a] == [i.id for i, _ in train_b]
    assert [i.id for i, _ in valid_a] == [i.id for i, _ in valid_b]
    assert [i.id for i, _ in test_a] == [i.id for i, _ in test_b]

    ids_train = {i.id for i, _ in train_a}
    ids_valid = {i.id for i, _ in valid_a}
    ids_test = {i.id for i, _ in test_a}
    assert ids_train.isdisjoint(ids_valid)
    assert ids_train.isdisjoint(ids_test)
    assert ids_valid.isdisjoint(ids_test)
    assert len(ids_train) + len(ids_valid) + len(ids_test) == len(issues)

    # Every category should appear in train, valid, and test for balanced input.
    for split in (train_a, valid_a, test_a):
        cats = {pred.category for _, pred in split}
        assert cats == set(CATEGORIES)

    db_path = tmp_path / "bugmemory.db"
    conn = connect(db_path)
    init_db(conn)
    upsert_issues(conn, issues)
    conn.close()

    out_dir = tmp_path / "triage"
    summary = export_triage_dataset(db_path=db_path, output_dir=out_dir, seed=42)
    assert summary["total_issues"] == len(issues)
    assert (out_dir / "summary.json").exists()

    for split_name in ("train", "valid", "test"):
        lines = (out_dir / f"{split_name}.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == summary["splits"][split_name]
        for line in lines:
            record = json.loads(line)
            assert [m["role"] for m in record["messages"]] == ["system", "user", "assistant"]
            parsed = parse_triage_json(record["messages"][-1]["content"])
            assert parsed is not None

    # Verify helper output schema directly.
    sample = build_jsonl_example(issues[0], labeled[0][1])
    assert sample["messages"][2]["role"] == "assistant"


def test_parse_triage_json_and_metrics() -> None:
    assert parse_triage_json('{"category": "validation", "severity": "high"}') == TriagePrediction(
        category="validation", severity="high"
    )
    assert parse_triage_json(
        '```json\n{"category": "queries_async", "severity": "medium"}\n```'
    ) == TriagePrediction(category="queries_async", severity="medium")
    assert parse_triage_json("not json at all") is None
    assert parse_triage_json('{"category": "unknown", "severity": "high"}') is None

    assert compute_macro_f1(["a", "b"], ["a", "b"], ["a", "b"]) == 1.0
    assert compute_macro_f1(["a", "b"], ["b", "a"], ["a", "b"]) == 0.0

    gold = [
        TriagePrediction(category="validation", severity="high"),
        TriagePrediction(category="relationships", severity="medium"),
    ]
    raw_outputs = [
        '{"category": "validation", "severity": "high"}',
        "broken output",
    ]
    metrics = evaluate_predictions(gold, raw_outputs, [10.0, 30.0])
    assert metrics.valid_json_rate == 0.5
    assert metrics.accuracy == 0.5
    assert metrics.p50_latency_ms == 20.0
    assert metrics.num_samples == 2

    md = format_comparison_markdown(
        metrics,
        metrics,
        base_model="base",
        adapter_path="adapters/triage_lora",
    )
    assert "Base (Zero-Shot)" in md
    assert "LoRA Fine-Tuned" in md


def test_mlflow_logging_uses_tmp_path(tmp_path: Path) -> None:
    base = evaluate_predictions(
        [TriagePrediction(category="validation", severity="high")],
        ["invalid"],
        [120.0],
    )
    lora = evaluate_predictions(
        [TriagePrediction(category="validation", severity="high")],
        ['{"category": "validation", "severity": "high"}'],
        [45.0],
    )
    tracking_dir = tmp_path / "mlruns"
    run_id = log_triage_run_to_mlflow(
        tracking_uri=str(tracking_dir),
        experiment_name="test-triage",
        params={"base_model": "mock-model", "iters": 10},
        base_metrics=base,
        lora_metrics=lora,
        comparison_markdown="# Comparison\n",
    )

    client = MlflowClient(tracking_uri=f"sqlite:///{(tracking_dir / 'mlflow.db').resolve()}")
    run = client.get_run(run_id)
    assert run.data.params["base_model"] == "mock-model"
    assert run.data.params["iters"] == "10"
    assert run.data.metrics["base_valid_json_rate"] == 0.0
    assert run.data.metrics["lora_valid_json_rate"] == 1.0
    assert run.data.metrics["lora_accuracy"] == 1.0
    assert run.data.metrics["lora_p50_latency_ms"] == 45.0

    artifacts = {a.path for a in client.list_artifacts(run_id)}
    assert "comparison.md" in artifacts
    assert "comparison.json" in artifacts


class FakeTriagePredictor:
    """Offline mock predictor for `POST /triage`."""

    def predict(self, request: TriageRequest) -> TriageResponse:
        assert request.title
        return TriageResponse(
            category="queries_async",
            severity="high",
            model_used="mock-lora",
            latency_ms=12.5,
        )


def test_triage_endpoint_with_mock_and_missing_adapter(tmp_path: Path) -> None:
    settings = Settings(triage_adapter_path=tmp_path / "missing_adapter")

    # Without injected predictor and missing adapter -> clean HTTP 503.
    client_no_adapter = TestClient(create_app(settings=settings))
    resp_503 = client_no_adapter.post("/triage", json={"title": "AsyncSession fails"})
    assert resp_503.status_code == 503
    assert "bugmemory-train-triage" in resp_503.json()["detail"]

    # With injected mock predictor -> HTTP 200.
    client_mock = TestClient(create_app(settings=settings, triage_predictor=FakeTriagePredictor()))
    resp_ok = client_mock.post(
        "/triage",
        json={"title": "AsyncSession rollback fails", "body": "Raises error", "labels": ["bug"]},
    )
    assert resp_ok.status_code == 200
    assert resp_ok.json() == {
        "category": "queries_async",
        "severity": "high",
        "model_used": "mock-lora",
        "latency_ms": 12.5,
    }

    # Empty title -> HTTP 422.
    resp_422 = client_mock.post("/triage", json={"title": ""})
    assert resp_422.status_code == 422
