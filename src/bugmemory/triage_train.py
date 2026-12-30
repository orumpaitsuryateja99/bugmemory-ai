"""Local MLX LoRA bug-triage fine-tuning, evaluation, and MLflow tracking."""

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from typing import Any, Protocol

from pydantic import ValidationError

from bugmemory.config import Settings
from bugmemory.schemas import (
    TriageEvalMetrics,
    TriagePrediction,
    TriageRequest,
    TriageResponse,
)
from bugmemory.triage_data import (
    CATEGORIES,
    SEVERITIES,
    SYSTEM_PROMPT,
    format_triage_user_prompt,
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{.*?\}", re.DOTALL)


class AdapterNotFoundError(FileNotFoundError):
    """Raised when triage LoRA adapter weights have not been trained yet."""


class TriagePredictor(Protocol):
    """Interface for bug-triage predictors (MLX runtime or test fakes)."""

    def predict(self, request: TriageRequest) -> TriageResponse:
        """Classify a bug issue into category and severity."""
        ...


def parse_triage_json(text: str) -> TriagePrediction | None:
    """Parse raw model output into a validated `TriagePrediction`, or None."""
    cleaned = text.strip()
    if not cleaned:
        return None

    candidates = [cleaned]
    fence_match = _FENCE_RE.search(cleaned)
    if fence_match:
        candidates.insert(0, fence_match.group(1).strip())
    obj_match = _JSON_OBJ_RE.search(cleaned)
    if obj_match:
        candidates.append(obj_match.group(0).strip())

    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        try:
            return TriagePrediction.model_validate(payload)
        except ValidationError:
            continue
    return None


def compute_macro_f1(
    y_true: Sequence[str],
    y_pred: Sequence[str | None],
    labels: Sequence[str],
) -> float:
    """Compute unweighted macro-F1 across the labels present in `y_true`."""
    if not y_true:
        return 0.0
    present = [label for label in labels if label in y_true]
    if not present:
        return 0.0

    f1_scores: list[float] = []
    for label in present:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        denom = (2 * tp) + fp + fn
        f1_scores.append((2 * tp) / denom if denom > 0 else 0.0)
    return sum(f1_scores) / len(f1_scores)


def evaluate_predictions(
    gold: Sequence[TriagePrediction],
    raw_outputs: Sequence[str],
    latencies_ms: Sequence[float],
) -> TriageEvalMetrics:
    """Compute macro-F1, exact-match accuracy, valid-JSON rate, and p50 latency."""
    if len(gold) != len(raw_outputs) or len(gold) != len(latencies_ms):
        raise ValueError("gold, raw_outputs, and latencies_ms must have identical lengths")

    n = len(gold)
    if n == 0:
        return TriageEvalMetrics(
            macro_f1=0.0,
            category_macro_f1=0.0,
            severity_macro_f1=0.0,
            accuracy=0.0,
            valid_json_rate=0.0,
            p50_latency_ms=0.0,
            num_samples=0,
        )

    parsed = [parse_triage_json(out) for out in raw_outputs]
    valid_count = sum(1 for pred in parsed if pred is not None)
    exact_matches = sum(1 for g, p in zip(gold, parsed) if p is not None and p == g)

    cat_f1 = compute_macro_f1(
        [g.category for g in gold],
        [p.category if p is not None else None for p in parsed],
        CATEGORIES,
    )
    sev_f1 = compute_macro_f1(
        [g.severity for g in gold],
        [p.severity if p is not None else None for p in parsed],
        SEVERITIES,
    )
    return TriageEvalMetrics(
        macro_f1=round((cat_f1 + sev_f1) / 2.0, 4),
        category_macro_f1=round(cat_f1, 4),
        severity_macro_f1=round(sev_f1, 4),
        accuracy=round(exact_matches / n, 4),
        valid_json_rate=round(valid_count / n, 4),
        p50_latency_ms=round(float(statistics.median(latencies_ms)), 2),
        num_samples=n,
    )


def format_comparison_markdown(
    base_metrics: TriageEvalMetrics,
    lora_metrics: TriageEvalMetrics,
    *,
    base_model: str,
    adapter_path: str,
) -> str:
    """Render a before/after Markdown comparison table for MLflow and stdout."""

    def _row(name: str, before: float, after: float, suffix: str = "") -> str:
        delta = after - before
        sign = "+" if delta >= 0 else ""
        return f"| {name} | {before:.4f}{suffix} | {after:.4f}{suffix} | {sign}{delta:.4f}{suffix} |"

    lines = [
        "# BugMemory Triage: Base vs. LoRA Comparison",
        "",
        f"- **Base model**: `{base_model}`",
        f"- **LoRA adapter**: `{adapter_path}`",
        f"- **Test samples**: {base_metrics.num_samples}",
        "",
        "| Metric | Base (Zero-Shot) | LoRA Fine-Tuned | Delta |",
        "| --- | ---: | ---: | ---: |",
        _row("Macro-F1 (avg)", base_metrics.macro_f1, lora_metrics.macro_f1),
        _row("Category Macro-F1", base_metrics.category_macro_f1, lora_metrics.category_macro_f1),
        _row("Severity Macro-F1", base_metrics.severity_macro_f1, lora_metrics.severity_macro_f1),
        _row("Exact-Match Accuracy", base_metrics.accuracy, lora_metrics.accuracy),
        _row("Valid JSON Rate", base_metrics.valid_json_rate, lora_metrics.valid_json_rate),
        _row("p50 Latency", base_metrics.p50_latency_ms, lora_metrics.p50_latency_ms, " ms"),
    ]
    return "\n".join(lines) + "\n"


def _normalize_tracking_uri(tracking_uri: str) -> str:
    """Resolve a local tracking directory to an MLflow 3.x SQLite URI."""
    if "://" in tracking_uri:
        return tracking_uri
    tracking_dir = Path(tracking_uri).resolve()
    tracking_dir.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{tracking_dir / 'mlflow.db'}"


def log_triage_run_to_mlflow(
    *,
    tracking_uri: str,
    experiment_name: str,
    params: dict[str, Any],
    base_metrics: TriageEvalMetrics,
    lora_metrics: TriageEvalMetrics,
    comparison_markdown: str,
    run_name: str = "qwen2.5-1.5b-lora-triage",
) -> str:
    """Log hyperparameters, base/LoRA metrics, and comparison artifacts to MLflow."""
    import mlflow

    mlflow.set_tracking_uri(_normalize_tracking_uri(tracking_uri))
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics(
            {
                f"base_{k}": float(v)
                for k, v in base_metrics.model_dump().items()
                if k != "num_samples"
            }
        )
        mlflow.log_metrics(
            {
                f"lora_{k}": float(v)
                for k, v in lora_metrics.model_dump().items()
                if k != "num_samples"
            }
        )
        mlflow.log_metric("num_test_samples", float(base_metrics.num_samples))
        mlflow.log_text(comparison_markdown, "comparison.md")
        mlflow.log_dict(
            {
                "params": params,
                "base": base_metrics.model_dump(),
                "lora": lora_metrics.model_dump(),
            },
            "comparison.json",
        )
        return str(run.info.run_id)


def load_jsonl_examples(path: Path) -> list[tuple[list[dict[str, str]], TriagePrediction]]:
    """Load chat JSONL records and their gold `TriagePrediction` labels."""
    records: list[tuple[list[dict[str, str]], TriagePrediction]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            messages: list[dict[str, str]] = payload["messages"]
            gold = parse_triage_json(messages[-1]["content"])
            if gold is None:
                raise ValueError(f"Invalid gold triage JSON in {path}: {messages[-1]['content']}")
            records.append((messages[:-1], gold))
    return records


def _generate_with_mlx(model: Any, tokenizer: Any, messages: list[dict[str, str]]) -> tuple[str, float]:
    from mlx_lm import generate

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    start = time.perf_counter()
    output = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=64,
        verbose=False,
    )
    latency_ms = (time.perf_counter() - start) * 1000.0
    return str(output), latency_ms


def _evaluate_mlx_model(
    base_model: str,
    adapter_path: Path | None,
    examples: Sequence[tuple[list[dict[str, str]], TriagePrediction]],
) -> TriageEvalMetrics:
    from mlx_lm import load

    model, tokenizer = load(
        base_model,
        adapter_path=str(adapter_path) if adapter_path is not None else None,
    )
    gold: list[TriagePrediction] = []
    outputs: list[str] = []
    latencies: list[float] = []
    for prompt_messages, target in examples:
        raw, latency_ms = _generate_with_mlx(model, tokenizer, prompt_messages)
        gold.append(target)
        outputs.append(raw)
        latencies.append(latency_ms)
    return evaluate_predictions(gold, outputs, latencies)


def train_lora_adapter(
    *,
    base_model: str,
    data_dir: Path,
    adapter_path: Path,
    iters: int = 100,
    batch_size: int = 2,
    learning_rate: float = 1e-4,
    lora_layers: int = 8,
) -> None:
    """Invoke `mlx_lm.lora` to fine-tune a local LoRA adapter on macOS arm64."""
    adapter_path.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm.lora",
        "--model",
        base_model,
        "--train",
        "--data",
        str(data_dir),
        "--adapter-path",
        str(adapter_path),
        "--iters",
        str(iters),
        "--batch-size",
        str(batch_size),
        "--learning-rate",
        str(learning_rate),
        "--num-layers",
        str(lora_layers),
        "--mask-prompt",
    ]
    subprocess.run(cmd, check=True)


class MLXTriagePredictor:
    """Lazy-loading local MLX LoRA predictor for `POST /triage`."""

    def __init__(self, base_model: str, adapter_path: Path) -> None:
        self.base_model = base_model
        self.adapter_path = adapter_path
        self._model: Any = None
        self._tokenizer: Any = None

    @property
    def adapter_ready(self) -> bool:
        """Return True if trained adapter weights exist on disk."""
        return (self.adapter_path / "adapters.safetensors").exists()

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if not self.adapter_ready:
            raise AdapterNotFoundError(
                f"LoRA adapter not found at {self.adapter_path}. "
                "Run `uv run bugmemory-train-triage` first."
            )
        if self._model is None or self._tokenizer is None:
            from mlx_lm import load

            self._model, self._tokenizer = load(
                self.base_model,
                adapter_path=str(self.adapter_path),
            )
        return self._model, self._tokenizer

    def predict(self, request: TriageRequest) -> TriageResponse:
        """Run local LoRA inference and return a structured `TriageResponse`."""
        model, tokenizer = self._ensure_loaded()
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": format_triage_user_prompt(
                    title=request.title,
                    body=request.body,
                    labels=request.labels,
                ),
            },
        ]
        raw, latency_ms = _generate_with_mlx(model, tokenizer, messages)
        parsed = parse_triage_json(raw)
        if parsed is None:
            raise RuntimeError(f"Model produced unparseable triage output: {raw!r}")
        return TriageResponse(
            category=parsed.category,
            severity=parsed.severity,
            model_used=f"{self.base_model}+lora:{self.adapter_path.name}",
            latency_ms=round(latency_ms, 2),
        )


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for `bugmemory-train-triage`."""
    settings = Settings()
    parser = argparse.ArgumentParser(
        description="Fine-tune and evaluate a local MLX LoRA bug-triage classifier."
    )
    parser.add_argument("--data-dir", type=Path, default=settings.triage_data_dir)
    parser.add_argument("--adapter-path", type=Path, default=settings.triage_adapter_path)
    parser.add_argument("--base-model", type=str, default=settings.triage_base_model)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lora-layers", type=int, default=8)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--mlflow-uri", type=str, default=settings.mlflow_tracking_uri)
    parser.add_argument("--experiment-name", type=str, default=settings.mlflow_experiment_name)
    args = parser.parse_args(argv)

    test_path = args.data_dir / "test.jsonl"
    if not test_path.exists():
        raise FileNotFoundError(
            f"Missing {test_path}. Run `uv run bugmemory-triage-data` first."
        )
    test_examples = load_jsonl_examples(test_path)

    print(f"[1/4] Evaluating base model (zero-shot): {args.base_model}")
    base_metrics = _evaluate_mlx_model(args.base_model, None, test_examples)

    if not args.eval_only:
        print(f"[2/4] Training LoRA adapter -> {args.adapter_path}")
        train_lora_adapter(
            base_model=args.base_model,
            data_dir=args.data_dir,
            adapter_path=args.adapter_path,
            iters=args.iters,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            lora_layers=args.lora_layers,
        )
    else:
        print("[2/4] Skipping training (--eval-only)")

    print(f"[3/4] Evaluating LoRA adapter: {args.adapter_path}")
    lora_metrics = _evaluate_mlx_model(args.base_model, args.adapter_path, test_examples)

    comparison_md = format_comparison_markdown(
        base_metrics,
        lora_metrics,
        base_model=args.base_model,
        adapter_path=str(args.adapter_path),
    )
    print("[4/4] Logging experiment to MLflow...")
    run_id = log_triage_run_to_mlflow(
        tracking_uri=args.mlflow_uri,
        experiment_name=args.experiment_name,
        params={
            "base_model": args.base_model,
            "adapter_path": str(args.adapter_path),
            "iters": args.iters,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "lora_layers": args.lora_layers,
            "eval_only": args.eval_only,
        },
        base_metrics=base_metrics,
        lora_metrics=lora_metrics,
        comparison_markdown=comparison_md,
    )
    print(f"MLflow run logged: {run_id}\n")
    print(comparison_md)


if __name__ == "__main__":
    main()
