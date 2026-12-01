from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    
def configure_threads(threads: int | None) -> None:
    if threads is None:
        return
    if threads < 1:
        raise ValueError("--threads must be a positive integer")
        
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(threads)
        
    try:
        import torch
        
        torch.set_num_threads(threads)
    except ImportError:
        pass
        
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="stemtext",
        description="Isolate vocals with Demucs (2 stems) and transcribe with faster-whisper.",
    )
    parser.add_argument("input", type=Path, help="Input audio or media file")
    parser.add_argument("-o", "--output", type=Path, help="Output file path")
    parser.add_argument(
        "-f",
        "--format",
        choices=["txt", "srt", "vtt", "json"],
        default="txt",
        help="Output transcript format (default: txt)",
    )
    parser.add_argument("-l", "--language", type=str, default=None, help="Language code (e.g. pl, en)")
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default="small",
        help="faster-whisper model size or path (default: small)",
    )
    parser.add_argument(
        "--compute-type",
        type=str,
        default="int8",
        help="CTranslate2 compute type for CPU/memory trade-off (default: int8)",
    )
    parser.add_argument(
        "-j",
        "--threads",
        type=int,
        default=None,
        help="Number of CPU threads for Demucs and faster-whisper",
    )
    parser.add_argument(
        "--segment-seconds",
        type=int,
        default=0,
        help="Split long input into chunks of N seconds before processing (0 = disabled)",
    )
    parser.add_argument(
        "--stem-model",
        type=str,
        default="htdemucs",
        help="Demucs model name for two-stem vocal separation (default: htdemucs)",
    )
    parser.add_argument(
        "--no-isolate",
        action="store_true",
        help="Skip vocal separation and pass input directly to ASR",
    )
    parser.add_argument(
        "--keep-vocals",
        type=Path,
        default=None,
        help="Save isolated vocals WAV to this path before cleanup",
    )
    parser.add_argument(
        "--no-vad",
        action="store_true",
        help="Disable Silero VAD filtering in faster-whisper",
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="Print transcript to stdout instead of writing a file",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress non-error status messages",
    )
    return parser.parse_args(argv)
    
def split_audio_chunks(input_path: Path, chunks_dir: Path, segment_seconds: int, quiet: bool) -> list[tuple[Path, float]]:
    if segment_seconds < 1:
        raise ValueError("--segment-seconds must be a positive integer")
        
    chunks_dir.mkdir(parents=True, exist_ok=True)
    pattern = chunks_dir / "chunk_%04d.wav"
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error" if quiet else "warning",
        "-i",
        str(input_path),
        "-f",
        "segment",
        "-segment_time",
        str(segment_seconds),
        "-c:a",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(pattern),
    ]
    subprocess.run(cmd, check=True)
    
    chunk_files = sorted(chunks_dir.glob("chunk_*.wav"))
    if not chunk_files:
        raise RuntimeError("ffmpeg produced no audio segments")
        
    return [(path, idx * float(segment_seconds)) for idx, path in enumerate(chunk_files)]
    
def isolate_vocals(input_path: Path, work_dir: Path, model_name: str, quiet: bool) -> Path:
    cmd = [
        sys.executable,
        "-m",
        "demucs",
        "--two-stems=vocals",
        "-n",
        model_name,
        "-o",
        str(work_dir),
        str(input_path),
    ]
    if quiet:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        subprocess.run(cmd, check=True)
        
    matches = list(work_dir.glob(f"{model_name}/*/vocals.wav"))
    if not matches:
        raise FileNotFoundError("Demucs finished without producing vocals.wav")
    return matches[0]
    
def concat_wav_files(parts: list[Path], out_path: Path, quiet: bool) -> None:
    if not parts:
        raise ValueError("No audio parts to concatenate")
        
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    if len(parts) == 1:
        shutil.copy2(parts[0], out_path)
        return
        
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error" if quiet else "warning"]
    for part in parts:
        cmd.extend(["-i", str(part)])
        
    inputs_spec = "".join(f"[{i}:a]" for i in range(len(parts)))
    filter_complex = f"{inputs_spec}concat=n={len(parts)}:v=0:a=1[aout]"
    
    cmd.extend([
        "-filter_complex",
        filter_complex,
        "-map",
        "[aout]",
        "-c:a",
        "pcm_s16le",
        "-y",
        str(out_path),
    ])
    subprocess.run(cmd, check=True)
    
def format_timestamp(seconds: float, sep: str = ",") -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{ms:03d}"
    
def render_transcript(segments: Iterable[TranscriptSegment], fmt: str) -> str:
    seg_list = [s for s in segments if s.text.strip()]
    
    if fmt == "txt":
        return "\n".join(seg.text.strip() for seg in seg_list) + ("\n" if seg_list else "")
        
    if fmt == "srt":
        lines: list[str] = []
        for idx, seg in enumerate(seg_list, start=1):
            start = format_timestamp(seg.start, ",")
            end = format_timestamp(seg.end, ",")
            lines.append(f"{idx}\n{start} --> {end}\n{seg.text.strip()}\n")
        return "\n".join(lines)
        
    if fmt == "vtt":
        lines = ["WEBVTT\n"]
        for seg in seg_list:
            start = format_timestamp(seg.start, ".")
            end = format_timestamp(seg.end, ".")
            lines.append(f"{start} --> {end}\n{seg.text.strip()}\n")
        return "\n".join(lines)
        
    if fmt == "json":
        payload = [
            {
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "text": seg.text.strip(),
            }
            for seg in seg_list
        ]
        return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        
    raise ValueError(f"Unsupported format: {fmt}")
    
def transcribe_file(
    model,
    audio_path: Path,
    language: str | None,
    use_vad: bool,
    time_offset: float = 0.0,
) -> list[TranscriptSegment]:
    raw_segments, _ = model.transcribe(
        str(audio_path),
        language=language,
        vad_filter=use_vad,
    )
    results: list[TranscriptSegment] = []
    for seg in raw_segments:
        text = seg.text.strip()
        if not text:
            continue
        results.append(
            TranscriptSegment(
                start=seg.start + time_offset,
                end=seg.end + time_offset,
                text=text,
            )
        )
    return results
    
def run_pipeline(args: argparse.Namespace) -> str:
    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")
        
    configure_threads(args.threads)
    
    from faster_whisper import WhisperModel
    
    model = WhisperModel(
        args.model,
        device="cpu",
        compute_type=args.compute_type,
        cpu_threads=args.threads or 0,
    )
    
    all_segments: list[TranscriptSegment] = []
    
    with tempfile.TemporaryDirectory(prefix="stemtext_") as tmp_str:
        tmp_dir = Path(tmp_str)
        kept_dir = tmp_dir / "kept_vocals"
        kept_vocals_parts: list[Path] = []
        
        if args.segment_seconds > 0:
            chunks = split_audio_chunks(args.input, tmp_dir / "chunks", args.segment_seconds, args.quiet)
        else:
            chunks = [(args.input, 0.0)]
            
        for idx, (chunk_path, offset) in enumerate(chunks):
            chunk_work = tmp_dir / f"work_{idx:04d}"
            chunk_work.mkdir(parents=True, exist_ok=True)
            audio_for_asr = chunk_path
            
            if not args.no_isolate:
                vocals_path = isolate_vocals(chunk_path, chunk_work, args.stem_model, args.quiet)
                if args.keep_vocals is not None:
                    kept_dir.mkdir(parents=True, exist_ok=True)
                    staged_part = kept_dir / f"part_{idx:04d}.wav"
                    shutil.copy2(vocals_path, staged_part)
                    kept_vocals_parts.append(staged_part)
                audio_for_asr = vocals_path
                
            seg_results = transcribe_file(
                model=model,
                audio_path=audio_for_asr,
                language=args.language,
                use_vad=not args.no_vad,
                time_offset=offset,
            )
            all_segments.extend(seg_results)
            
            # Bezpieczne czyszczenie katalogu roboczego segmentu (kopie w kept_dir pozostają nienaruszone)
            shutil.rmtree(chunk_work, ignore_errors=True)
            if chunk_path != args.input and chunk_path.exists():
                chunk_path.unlink(missing_ok=True)
                
        if args.keep_vocals is not None and kept_vocals_parts:
            concat_wav_files(kept_vocals_parts, args.keep_vocals, args.quiet)
            
    return render_transcript(all_segments, args.format)
    
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        rendered = run_pipeline(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
        
    if args.stdout:
        sys.stdout.write(rendered)
        return 0
        
    out_path = args.output or args.input.with_suffix(f".{args.format}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")
    if not args.quiet:
        print(f"Saved: {out_path}")
    return 0
    
if __name__ == "__main__":
    raise SystemExit(main())
