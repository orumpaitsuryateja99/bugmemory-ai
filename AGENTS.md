# BugMemory AI — Workspace Rules

## Tech Stack & Environment
- Use `uv` for all dependency management and script execution (`uv add`, `uv run pytest`).
- Python 3.11+ with strict type hints and Pydantic v2 models for all schemas.
- Keep modules small and testable under `src/bugmemory/` with matching tests in `tests/`.

## Architecture Constraints
- SQLite is the source of truth for GitHub issues and comments; ChromaDB is a rebuildable index.
- Every LLM response must validate cited Issue IDs against retrieved chunks; abstain if evidence is insufficient.
- Never hardcode API keys; load secrets from `.env` via `pydantic-settings`.

## Workflow & Learning Rules
- Always write or update unit tests in `tests/` and run `uv run pytest` to verify every milestone.
- Do not add LiteLLM, Langfuse, MLflow, or LoRA code until explicitly asked in a later milestone.
- Keep diffs small and explain any non-obvious Python patterns (async, generators, Pydantic validators) briefly in the walkthrough.