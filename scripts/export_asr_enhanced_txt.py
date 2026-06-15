#!/usr/bin/env python3

import argparse
import csv
import subprocess
import tempfile
import time
from pathlib import Path

import whisper

from asr_tools import enhanced_sentence_split, format_segments_per_line, normalize_text, render_asr_txt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Whisper ASR results into standardized txt files.")
    parser.add_argument("--video-dir", type=Path, required=True, help="Directory containing input videos.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for per-video txt outputs.")
    parser.add_argument("--index-csv", type=Path, default=None, help="Path to ASR index CSV. Defaults to <output-dir>/asr_index.csv.")
    parser.add_argument("--model-size", default="small", choices=["tiny", "base", "small", "medium", "large"], help="Whisper model size.")
    parser.add_argument("--video-glob", default="*.mp4", help="Video glob pattern, e.g. '*.mp4'.")
    parser.add_argument("--language", default="zh", help="Language hint passed to Whisper.")
    parser.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
    parser.add_argument("--limit", type=int, default=0, help="Process only first N videos. 0 means all.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing txt outputs.")
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "whisper", help="Whisper model cache directory.")
    parser.add_argument("--device", default=None, help="Optional device such as cpu, cuda, cuda:0.")
    return parser.parse_args()


def extract_audio(video_path: Path, audio_path: Path) -> None:
    cmd = [
        "ffmpeg",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-y",
        str(audio_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr[:500])


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    index_csv = args.index_csv or (args.output_dir / "asr_index.csv")
    index_csv.parent.mkdir(parents=True, exist_ok=True)

    model = whisper.load_model(args.model_size, device=args.device, download_root=str(args.cache_dir))

    videos = sorted(args.video_dir.glob(args.video_glob))
    if args.limit > 0:
        videos = videos[: args.limit]

    rows = []
    total = len(videos)
    for idx, video_path in enumerate(videos, start=1):
        video_id = video_path.stem
        txt_path = args.output_dir / f"{video_id}.txt"
        if txt_path.exists() and not args.overwrite:
            rows.append(
                {
                    "video_id": video_id,
                    "video_name": video_path.name,
                    "success": 1,
                    "elapsed_seconds": 0.0,
                    "raw_chars": "",
                    "segment_count": "",
                    "enhanced_sentence_count": "",
                    "error": "skipped_exists",
                }
            )
            continue

        print(f"[{idx}/{total}] {video_path.name}", flush=True)
        start_time = time.time()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            audio_path = Path(tmp.name)

        try:
            extract_audio(video_path, audio_path)
            result = model.transcribe(
                str(audio_path),
                language=args.language,
                task=args.task,
                fp16=False,
                verbose=None,
            )
            raw_text = normalize_text(result.get("text", ""))
            segments = result.get("segments", []) or []
            segment_lines = format_segments_per_line(segments)
            enhanced_sentences = enhanced_sentence_split(segments)
            txt_path.write_text(
                render_asr_txt(raw_text, segment_lines, enhanced_sentences),
                encoding="utf-8",
            )
            rows.append(
                {
                    "video_id": video_id,
                    "video_name": video_path.name,
                    "success": 1,
                    "elapsed_seconds": round(time.time() - start_time, 2),
                    "raw_chars": len(raw_text),
                    "segment_count": len(segment_lines),
                    "enhanced_sentence_count": len(enhanced_sentences),
                    "error": "",
                }
            )
        except Exception as exc:  # noqa: BLE001
            rows.append(
                {
                    "video_id": video_id,
                    "video_name": video_path.name,
                    "success": 0,
                    "elapsed_seconds": round(time.time() - start_time, 2),
                    "raw_chars": 0,
                    "segment_count": 0,
                    "enhanced_sentence_count": 0,
                    "error": str(exc)[:500],
                }
            )
        finally:
            audio_path.unlink(missing_ok=True)

    fieldnames = [
        "video_id",
        "video_name",
        "success",
        "elapsed_seconds",
        "raw_chars",
        "segment_count",
        "enhanced_sentence_count",
        "error",
    ]
    with index_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    success_count = sum(int(row["success"]) for row in rows)
    print(f"done: total={len(rows)} success={success_count} fail={len(rows) - success_count}")
    print(f"index csv: {index_csv}")


if __name__ == "__main__":
    main()
