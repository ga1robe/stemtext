# syntax=docker/dockerfile:1

FROM python:3.11-slim-bookworm AS runtime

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

# Kod projektu kopiowany dopiero po instalacji ciężkich zależności.
COPY pyproject.toml .
COPY stemtext/ ./stemtext/

RUN python -m pip install --no-deps --no-build-isolation .

WORKDIR /data
ENTRYPOINT ["stemtext"]


# Obraz do pracy w VS Code; zależności są odziedziczone z runtime.
FROM runtime AS dev

WORKDIR /workspace
ENTRYPOINT ["sleep", "infinity"]
