FROM ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 AS uv
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS base
FROM base AS build
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY src/ src/
COPY configs/ configs/
COPY data/raw/wikidata_india.json data/raw/
RUN uv sync --locked --no-dev && .venv/bin/place prepare && .venv/bin/place train     && chmod a+r data/processed/places.parquet artifacts/places.npz

FROM base AS runtime
WORKDIR /app
COPY --from=build /app/.venv .venv
COPY --from=build /app/src src
COPY --from=build /app/configs/recommender.toml configs/recommender.toml
COPY --from=build /app/data/processed/places.parquet data/processed/places.parquet
COPY --from=build /app/artifacts/places.npz artifacts/places.npz
USER 65532:65532
ENV PLACE_HOST=0.0.0.0 PLACE_PORT=8000 PYTHONDONTWRITEBYTECODE=1
EXPOSE 8000
HEALTHCHECK CMD [".venv/bin/python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=2).close()"]
CMD [".venv/bin/place", "serve"]
