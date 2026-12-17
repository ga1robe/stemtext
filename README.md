# stemtext

Lightweight CLI for Linux that isolates the vocal stem (`vocals` / `no_vocals`) with **Demucs** and transcribes speech locally using **faster-whisper**. Designed for recordings with music or background noise where raw speech recognition struggles.

## Features

- **2-stem vocal isolation** via Demucs (`--two-stems=vocals`) before ASR, with `--no-isolate` when speech is already clean.
- **Fast local transcription** via `faster-whisper` (CTranslate2) on CPU (`int8` by default) with Silero VAD filtering enabled.
- **Long-recording chunking** (`--segment-seconds`) with time-offset preservation and automatic cleanup in a temporary directory.
- **Multiple output formats**: `txt`, `srt`, `vtt`, `json`, or `--stdout` for shell pipelines.
- **Safe vocal export** (`--keep-vocals`) with `ffmpeg` concatenation across segments.

## System Requirements

- Linux (x86_64 / ARM64)
- `ffmpeg` and `libsndfile1`
- Python `>=3.10`

## Installation (Linux)

```bash
pip install --break-system-packages .
```

## Container Build & Run (CPU)

```/bin/bash
/usr/bin/docker build -t stemtext:cpu .

/usr/bin/docker run --rm \
  -v "$PWD:/data" \
  stemtext:cpu "data/[podcast] Magda Kowalczyk - seria wracam do siebie #afirmacje.wav" -l pl -m small -j 4 --segment-seconds 600
```

## Usage Examples

```/bin/bash
# Basic transcription to recording.txt
stemtext recording.mp3

# Polish subtitles with explicit CPU thread limit and 10-minute segments
stemtext long_talk.wav -l pl -m small -f srt -j 4 --segment-seconds 600

# Save isolated vocals WAV alongside JSON transcript
stemtext noisy_interview.m4a -f json --keep-vocals isolated_vocals.wav

# Skip Demucs separation and print directly to stdout
stemtext clean_voice.wav --no-isolate --stdout | head -n 20
```

## CLI Flags

| Flag | Description | Default |
| :----------- | :------------: | ------------: |
| `input` | Input audio or media file path | required |
| `-o`, `--output` | Output file path | `<input>.<format>` |
| `-f`, `--format` | Output format: `txt`, `srt`, `vtt`, `json` | `txt` |
| `-l`, `--language` | Language code (e.g. `pl`, `en`) | auto |
| `-m`, `--model` | `faster-whisper` model size or local path | `small` |
| `--compute-type` | CTranslate2 compute type (`int8`, `int8_float16`, `float32`) | `int8` |
| `-j`, `--threads` | CPU thread count for PyTorch / CTranslate2 | auto |
| `--segment-seconds` | Split input into chunks of `N` seconds (`0` = disabled) | `0` |
| `--stem-model` | Demucs 2-stem model name | `htdemucs` |
| `--no-isolate` | Skip Demucs vocal isolation | `false` |
| `--keep-vocals` | Export isolated `vocals.wav` to path | `null` |
| `--no-vad` | Disable Silero VAD filtering | `false` |
| `--stdout` | Write transcript to `stdout` instead of a file | `false` |
| `-q`, `--quiet` | Suppress non-error status messages | `false` |

## License

Distributed under the [stemtext Personal Use License](LICENSE).
Commercial use requires separate written permission from the copyright holder. Check individual component licenses (`Demucs`, `Torch`, `Faster-Whisper`) before commercial deployment.
