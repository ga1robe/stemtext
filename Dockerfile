# syntax=docker/dockerfile:1

FROM python:3.11-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4 \
    NUMEXPR_NUM_THREADS=4 \
    PATH="/opt/venv/bin:$PATH"

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv

# Najpierw zależności — ta warstwa nie będzie przebudowywana po zmianie kodu.
# PyTorch: wybierz wariant CPU, bo narzędzie działa na CPU.
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        torch torchaudio \
    && python -m pip install \
        "demucs>=4.0.0" \
        "faster-whisper>=1.0.0"

WORKDIR /opt/stemtext

# Copy project code only after installing the large dependencies.
COPY pyproject.toml .
COPY stemtext/ ./stemtext/

RUN python -m pip install --no-deps --no-build-isolation .

# Image for VS Code; dependencies are inherited from the base image.
FROM base AS dev

WORKDIR /workspace
ENTRYPOINT ["sleep", "infinity"]

# Keep the runnable image as the default build target.
FROM base AS runtime

WORKDIR /data
ENTRYPOINT ["stemtext"]
