# syntax=docker/dockerfile:1
FROM node:22-bookworm-slim AS web-builder
WORKDIR /web

# pnpm is the project's package manager (pinned via package.json#packageManager).
RUN corepack enable

COPY web/package.json web/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile

COPY web/ ./
# vite outDir is ../muscriptor/web_dist, i.e. /muscriptor/web_dist in this stage.
RUN pnpm run build


FROM python:3.13-bookworm AS runtime


ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# fluidsynth is required at runtime for MIDI auralization (the /auralize endpoint).
RUN apt-get update \
    && apt-get install -y --no-install-recommends fluidsynth \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install \
    --index-url https://download.pytorch.org/whl/cpu \
    torch

COPY pyproject.toml README.md LICENSE ./
COPY muscriptor/ ./muscriptor/
COPY --from=web-builder /muscriptor/web_dist ./muscriptor/web_dist
RUN python -m pip install .

# Pre-fetch the soundfonts (253 MB: .sf2 for /auralize, .sf3 for the web UI)
# into the image so a sleeping Space does not download them on every cold start.
RUN python -c "from muscriptor.soundfonts import SF2_URL, SF3_URL; from muscriptor.utils.download import download_if_necessary; download_if_necessary(SF2_URL); download_if_necessary(SF3_URL)"


EXPOSE 7860
ENTRYPOINT ["muscriptor", "serve", "--host", "0.0.0.0"]
CMD ["--port", "7860", "--model", "medium", "--device", "cpu"]
