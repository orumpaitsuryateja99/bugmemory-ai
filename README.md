# BugMemory AI

**Citation-verified bug investigation and local LoRA issue triage powered by Hybrid RAG, LiteLLM routing, Langfuse observability, and MLflow-tracked fine-tuning.**

BugMemory AI ingests public GitHub issues and comments into SQLite (source of truth), builds rebuildable BM25 + ChromaDB vector indexes, answers debugging questions with strict citation validation and offline abstention, routes LLM calls with automatic fallback via LiteLLM, and includes a locally fine-tuned Apple Silicon MLX LoRA classifier for issue triage.

---

## Architecture

```mermaid
flowchart LR
    GH["GitHub REST API"] --> ING["Ingestion Pipeline<br/>(SQLite source of truth)"]
    ING --> IDX["Chunker + Indexer<br/>(BM25 + ChromaDB)"]
    IDX --> RET["Hybrid Retriever<br/>(RRF + Noise Filter)"]
    RET --> GATE{"Offline Abstention<br/>Gate"}
    GATE -- "Below threshold" --> ABS["Abstained Response<br/>(0 LLM calls)"]
    GATE -- "Sufficient evidence" --> LLM["LiteLLM Router<br/>(Gemini primary/fallback)"]
    LLM --> VAL["Citation Validator<br/>(Pydantic v2)"]
    LLM -. "Traces & cost" .-> LF["Langfuse"]
    VAL --> API["FastAPI Service<br/>(:8000)"]
    TR["Local MLX LoRA Triage<br/>(Qwen2.5-1.5B, macOS arm64)"] --> API
    TR -. "Metrics & artifacts" .-> MF["MLflow"]
    API --> UI["Streamlit Demo UI<br/>(:8501)"]
```

### Key Engineering Highlights
- **SQLite as source of truth, ChromaDB as a rebuildable index** — indexes can be dropped and reconstructed deterministically from `data/bugmemory.db`.
- **Hybrid Retrieval (RRF) + Offline Abstention** — combines `rank-bm25` lexical search with `all-MiniLM-L6-v2` dense embeddings via Reciprocal Rank Fusion and gates out-of-scope queries before making any LLM call.
- **Strict Citation Validation** — every cited `issue_id` in the LLM JSON output is validated against the retrieved evidence chunks using Pydantic v2.
- **Resilient LLM Routing & Tracing** — `litellm.Router` handles primary/fallback Gemini models with bounded retries and Langfuse tracing (safe no-op when unconfigured in CI/offline mode).
- **Local MLX LoRA Fine-Tuning** — Apple Silicon (`darwin/arm64`) environment marker keeps Linux/Docker builds and Ubuntu CI clean while enabling local Qwen2.5-1.5B LoRA triage tracked in MLflow.

---

## Benchmarks

### 1. Retrieval & Offline Abstention (`eval/latest_report.json`)

Evaluated across **20 in-scope** and **5 out-of-scope** queries (`top_k=5`, `MIN_DENSE_SIMILARITY=0.45`):

| Mode | Recall@5 | MRR | p50 Latency | p95 Latency | Offline Abstention |
| --- | ---: | ---: | ---: | ---: | ---: |
| `keyword` (BM25) | 0.950 | 0.867 | 2.53 ms | 3.31 ms | 0.0% (0/5) |
| `dense` (ChromaDB) | 1.000 | 0.938 | 6.37 ms | 8.69 ms | 100.0% (5/5) |
| **`hybrid` (RRF + Noise Filter)** | **1.000** | **0.950** | **7.78 ms** | **9.41 ms** | **100.0% (5/5)** |

### 2. Base vs. LoRA Triage (`mlruns/`, MLflow-tracked)

- **Base model:** `mlx-community/Qwen2.5-1.5B-Instruct-4bit`
- **Adapter:** `adapters/triage_lora`
- **Test set:** 15 held-out GitHub issues

| Metric | Base (Zero-Shot) | LoRA Fine-Tuned | Delta |
| --- | ---: | ---: | ---: |
| Exact-Match Accuracy | 26.7% | **40.0%** | **+13.3 pp** |
| Macro-F1 (avg) | **0.44** (0.4418) | 0.39 (0.3922) | -0.05 |
| Category Macro-F1 | 0.5835 | 0.5343 | -0.0492 |
| Severity Macro-F1 | 0.3000 | 0.2500 | -0.0500 |
| Valid JSON Rate | 100.0% | 100.0% | +0.0% |
| p50 Latency | 643.3 ms | 663.2 ms | +19.9 ms |

> **Tradeoff note:** On a small 15-sample test split, LoRA fine-tuning improved **Exact-Match Accuracy** (`26.7% -> 40.0%`) while slightly lowering **Macro-F1** (`0.44 -> 0.39`) because the adapter shifted predictions toward frequent category/severity combinations at the expense of rare-class recall.

---

## Quickstart

### Option A: Local Development with `uv`

1. **Install dependencies and configure environment:**
   ```bash
   cp .env.example .env
   # Add GEMINI_API_KEY in .env for live /analyze calls
   uv sync
   ```

2. **Ingest GitHub issues and build local indexes:**
   ```bash
   uv run bugmemory-ingest
   uv run bugmemory-index
   uv run bugmemory-eval
   ```

3. **Run the FastAPI backend (Terminal 1):**
   ```bash
   uv run uvicorn bugmemory.api:app --reload
   ```

4. **Run the Streamlit UI (Terminal 2):**
   ```bash
   uv run streamlit run ui/app.py
   ```
   Open [http://127.0.0.1:8501](http://127.0.0.1:8501) in your browser.

5. **Run the test suite:**
   ```bash
   uv run pytest -v
   ```

### Option B: Docker Compose

Ensure `.env` exists and `./data` contains your ingested SQLite DB and indexes (optional — the API starts cleanly with empty indexes if `./data` is empty).

```bash
docker compose up --build
```

- FastAPI docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Streamlit UI: [http://127.0.0.1:8501](http://127.0.0.1:8501)

> **Note on LoRA Triage in Docker/Linux:** `mlx-lm` is gated to `sys_platform == 'darwin' and platform_machine == 'arm64'`. In Linux containers without trained MLX adapter weights, `POST /triage` returns `503` and the Streamlit **Local LoRA Triage** tab displays a clean unavailable notice while `/analyze` works normally.

---

## Optional: Local MLX LoRA Training (Apple Silicon only)

```bash
uv run bugmemory-triage-data
uv run bugmemory-train-triage
```

---

## Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `GITHUB_TOKEN` | _(blank)_ | Optional GitHub PAT for higher API rate limits |
| `GITHUB_REPO` | `fastapi/sqlmodel` | Default repository to ingest (`owner/name`) |
| `GEMINI_API_KEY` | _(blank)_ | Required for live `POST /analyze` generation |
| `LLM_PRIMARY_MODEL` | `gemini/gemini-3.5-flash-lite` | Primary LiteLLM deployment |
| `LLM_FALLBACK_MODELS` | `gemini/gemini-3.5-flash` | Comma-separated fallback models |
| `MIN_DENSE_SIMILARITY` | `0.45` | Offline abstention cosine-similarity threshold |
| `LANGFUSE_PUBLIC_KEY` / `SECRET_KEY` | _(blank)_ | Optional Langfuse tracing (no-op if blank) |
| `API_BASE_URL` | `http://127.0.0.1:8000` | Backend URL used by `ui/app.py` |
