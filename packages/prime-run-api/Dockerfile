FROM python:3.13-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.12.23 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY src src
RUN uv sync --frozen --no-dev --no-editable --no-cache

FROM python:3.13-slim
COPY --from=build /app/.venv /app/.venv
ENV PYTHONDONTWRITEBYTECODE=1 TOKIO_WORKER_THREADS=1
USER 65532:65532
ENTRYPOINT ["/app/.venv/bin/prime-run-api"]
