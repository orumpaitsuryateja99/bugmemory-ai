"""Build deterministic, stratified instruction-tuning JSONL splits for bug triage."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence
import json
from pathlib import Path
import random
from typing import Any

from bugmemory.config import Settings
from bugmemory.db import connect, list_issues
from bugmemory.schemas import Issue, TriageCategory, TriagePrediction, TriageSeverity

CATEGORIES: tuple[TriageCategory, ...] = (
    "validation",
    "relationships",
    "migrations_schema",
    "queries_async",
    "typing_other",
)
SEVERITIES: tuple[TriageSeverity, ...] = ("high", "medium", "low")

SYSTEM_PROMPT = (
    "You are BugMemory Triage, a GitHub issue classifier for fastapi/sqlmodel. "
    "Classify the issue and respond with ONLY a valid JSON object matching:\n"
    '{"category": "<validation|relationships|migrations_schema|queries_async|typing_other>", '
    '"severity": "<high|medium|low>"}\n'
    "Do not include markdown fences or extra commentary."
)

# Priority-ordered keyword rules for deterministic category assignment.
_CATEGORY_KEYWORDS: tuple[tuple[TriageCategory, tuple[str, ...]], ...] = (
    (
        "relationships",
        (
            "relationship",
            "foreign key",
            "foreign_key",
            "cascade",
            "back_populates",
            "link_model",
            "many-to-many",
            "one-to-many",
            "many to many",
            "one to many",
            "selectinload",
            "joinedload",
            "lazy=",
            "sa_relationship",
        ),
    ),
    (
        "migrations_schema",
        (
            "alembic",
            "migration",
            "create_all",
            "sa_column",
            "primary key",
            "primary_key",
            "constraint",
            "table=true",
            "registry=",
            "column type",
            "order of columns",
            "foreignkey",
            "unique=",
            "index=",
            "__tablename__",
            "check constraint",
            "enum column",
            "mapped table",
            "dynamic schema",
            "specify schema",
            "duckdb",
            "array of point",
            "comment on",
        ),
    ),
    (
        "queries_async",
        (
            "asyncsession",
            "async ",
            "asyncio",
            "await ",
            "select(",
            "exec(",
            ".union(",
            ".scalars(",
            "rollback",
            "refresh",
            "commit",
            "session",
            "instancestate",
            "model_copy",
            "upsert",
            "deferred column",
            "query",
            "where(",
            "join(",
        ),
    ),
    (
        "validation",
        (
            "pydantic",
            "validat",
            "field(",
            "alias",
            "configdict",
            "model_config",
            "sqlmodelconfig",
            "annotated",
            "datetime",
            "timezone",
            "serializ",
            "default_factory",
            "validator",
            "from_orm",
            "model_validate",
            "decoupling",
            "emailstr",
            "discriminated union",
            "optional",
            "nested",
        ),
    ),
)

_TYPING_OTHER_TITLE_KEYWORDS = (
    "typing.",
    "type hint",
    "type check",
    "overload",
    "pyright",
    "pylance",
    "mypy",
    "vscode",
    "pycharm",
    "autocomplete",
    "docs ",
    "documentation",
    "tutorial",
    "migration guide",
)

_HIGH_SEVERITY_LABELS = frozenset({"bug", "confirmed", "regression", "critical"})
_LOW_SEVERITY_LABELS = frozenset({"docs", "documentation", "feature", "polar"})
_HIGH_SEVERITY_KEYWORDS = (
    "[bug]",
    "notimplementederror",
    "silently lost",
    "fails to",
    "invalidrequesterror",
    "could not assemble",
    "exception",
    "traceback",
    "crash",
    "broken",
    "regression",
    "deadlock",
    "corrupt",
    "error:",
    "does not work",
    "doesn't work",
    "not working",
    "disappear",
)


def classify_issue(issue: Issue) -> TriagePrediction:
    """Derive deterministic category and severity labels for a GitHub issue."""
    labels_lower = {label.strip().lower() for label in issue.labels}
    title_lower = issue.title.lower()
    body_sample = issue.body[:1200].lower()
    combined = f"{title_lower}\n{body_sample}"

    # Match explicit typing/tooling/docs titles first, then domain keywords in title, then body.
    category: TriageCategory = "typing_other"
    if any(kw in title_lower for kw in _TYPING_OTHER_TITLE_KEYWORDS):
        category = "typing_other"
    else:
        for candidate, keywords in _CATEGORY_KEYWORDS:
            if any(kw in title_lower for kw in keywords):
                category = candidate
                break
        else:
            for candidate, keywords in _CATEGORY_KEYWORDS:
                if any(kw in body_sample for kw in keywords):
                    category = candidate
                    break

    if (
        labels_lower & _HIGH_SEVERITY_LABELS
        or any(kw in combined for kw in _HIGH_SEVERITY_KEYWORDS)
        or issue.comments_count >= 15
    ):
        severity: TriageSeverity = "high"
    elif (
        labels_lower & _LOW_SEVERITY_LABELS
        or (len(issue.title.strip()) < 20 and len(issue.body.strip()) < 80 and issue.comments_count <= 2)
    ):
        severity = "low"
    else:
        severity = "medium"

    return TriagePrediction(category=category, severity=severity)


def format_triage_user_prompt(
    title: str,
    body: str = "",
    labels: Sequence[str] = (),
    *,
    max_body_chars: int = 1200,
) -> str:
    """Format an issue into the consistent user prompt used for training and inference."""
    label_text = ", ".join(labels) if labels else "none"
    trimmed_body = body.strip()[:max_body_chars] if body.strip() else "(empty)"
    return f"Title: {title.strip()}\nLabels: {label_text}\nBody: {trimmed_body}"


def build_jsonl_example(
    issue: Issue,
    prediction: TriagePrediction,
    *,
    max_body_chars: int = 1200,
) -> dict[str, Any]:
    """Build a single `mlx-lm` chat instruction-tuning record."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": format_triage_user_prompt(
                    title=issue.title,
                    body=issue.body,
                    labels=issue.labels,
                    max_body_chars=max_body_chars,
                ),
            },
            {
                "role": "assistant",
                "content": json.dumps(prediction.model_dump(), separators=(",", ":")),
            },
        ]
    }


def stratified_split(
    items: Sequence[tuple[Issue, TriagePrediction]],
    *,
    train_ratio: float = 0.70,
    valid_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[
    list[tuple[Issue, TriagePrediction]],
    list[tuple[Issue, TriagePrediction]],
    list[tuple[Issue, TriagePrediction]],
]:
    """Deterministically split labeled issues into stratified train/valid/test lists."""
    if not (0 < train_ratio < 1 and 0 < valid_ratio < 1 and train_ratio + valid_ratio < 1):
        raise ValueError("train_ratio and valid_ratio must be in (0, 1) and sum to < 1")

    rng = random.Random(seed)
    by_category: dict[TriageCategory, list[tuple[Issue, TriagePrediction]]] = defaultdict(list)
    for item in items:
        by_category[item[1].category].append(item)

    train: list[tuple[Issue, TriagePrediction]] = []
    valid: list[tuple[Issue, TriagePrediction]] = []
    test: list[tuple[Issue, TriagePrediction]] = []

    for category in sorted(by_category):
        group = list(by_category[category])
        rng.shuffle(group)
        n = len(group)
        if n <= 2:
            train.extend(group)
            continue

        n_test = max(1, round(n * (1.0 - train_ratio - valid_ratio)))
        n_valid = max(1, round(n * valid_ratio))
        if n_valid + n_test >= n:
            n_test = 1
            n_valid = max(0, n - 2)
        n_train = n - n_valid - n_test

        train.extend(group[:n_train])
        valid.extend(group[n_train : n_train + n_valid])
        test.extend(group[n_train + n_valid :])

    rng.shuffle(train)
    rng.shuffle(valid)
    rng.shuffle(test)
    return train, valid, test


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _distribution(items: Sequence[tuple[Issue, TriagePrediction]]) -> dict[str, dict[str, int]]:
    return {
        "category": dict(sorted(Counter(pred.category for _, pred in items).items())),
        "severity": dict(sorted(Counter(pred.severity for _, pred in items).items())),
    }


def export_triage_dataset(
    *,
    db_path: Path,
    output_dir: Path,
    train_ratio: float = 0.70,
    valid_ratio: float = 0.15,
    seed: int = 42,
    max_body_chars: int = 1200,
) -> dict[str, Any]:
    """Read issues from SQLite, label them deterministically, and write JSONL splits."""
    conn = connect(db_path)
    try:
        issues = list_issues(conn)
    finally:
        conn.close()

    labeled = [(issue, classify_issue(issue)) for issue in issues]
    train, valid, test = stratified_split(
        labeled,
        train_ratio=train_ratio,
        valid_ratio=valid_ratio,
        seed=seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    splits = {"train": train, "valid": valid, "test": test}
    for name, items in splits.items():
        examples = [
            build_jsonl_example(issue, pred, max_body_chars=max_body_chars)
            for issue, pred in items
        ]
        _write_jsonl(output_dir / f"{name}.jsonl", examples)

    summary: dict[str, Any] = {
        "total_issues": len(labeled),
        "seed": seed,
        "splits": {name: len(items) for name, items in splits.items()},
        "overall_distribution": _distribution(labeled),
        "split_distributions": {name: _distribution(items) for name, items in splits.items()},
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for `bugmemory-triage-data`."""
    settings = Settings()
    parser = argparse.ArgumentParser(
        description="Export stratified BugMemory triage JSONL splits for mlx-lm LoRA."
    )
    parser.add_argument("--db-path", type=Path, default=settings.db_path)
    parser.add_argument("--output-dir", type=Path, default=settings.triage_data_dir)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--valid-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    summary = export_triage_dataset(
        db_path=args.db_path,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
