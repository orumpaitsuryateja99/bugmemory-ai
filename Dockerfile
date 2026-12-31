# Stage 1: Install locked Python dependencies with uv on Linux
FROM python:3.11-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

WORKDIR /app

# Install dependencies first for layer caching (mlx-lm is skipped on Linux via marker)
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

# Copy application source and install the local package
COPY src/ ./src/
COPY ui/ ./ui/
RUN uv sync --locked --no-dev

# Stage 2: Lean runtime image
FROM python:3.11-slim AS runtime

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY --from=builder /app/ui /app/ui
COPY pyproject.toml uv.lock README.md ./

EXPOSE 8000 8501

CMD ["uvicorn", "bugmemory.api:app", "--host", "0.0.0.0", "--port", "8000"]
