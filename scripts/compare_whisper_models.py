#!/usr/bin/env python3
import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import whisper

from asr_tools import enhanced_sentence_split, format_segments_per_line, normalize_text

DEFAULT_MODELS = ("small", "medium")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Whisper models on the same video list.")
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--video-list-file", type=Path, required=True, help="Text file with one video filename per line.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--video-count", type=int, default=8)
    parser.add_argument("--language", default="zh")
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "whisper")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def load_video_list(video_list_file: Path, limit: int) -> List[str]:
    names = [line.strip() for line in video_list_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    return names[:limit]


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


def load_models(model_names: Sequence[str], cache_dir: Path, device: Optional[str]) -> Dict[str, object]:
    models = {}
    for model_name in model_names:
        print(f"loading model: {model_name}", flush=True)
        models[model_name] = whisper.load_model(model_name, device=device, download_root=str(cache_dir))
    return models


def transcribe_with_model(model_name: str, model: object, audio_path: Path, language: str) -> Dict:
    start_time = time.time()
    result = model.transcribe(str(audio_path), language=language, task="transcribe", fp16=False, verbose=None)
    elapsed = round(time.time() - start_time, 2)
    segments = result.get("segments", []) or []
    enhanced_lines = enhanced_sentence_split(segments)
    return {
        "model_name": model_name,
        "elapsed_seconds": elapsed,
        "language": result.get("language", language),
        "raw_text": normalize_text(result.get("text", "")),
        "segment_line_text": "\n".join(format_segments_per_line(segments)),
        "enhanced_sentence_text": "\n".join(enhanced_lines),
        "segment_count": len(format_segments_per_line(segments)),
        "enhanced_sentence_count": len(enhanced_lines),
        "segments": segments,
    }


def build_markdown_report(videos: Sequence[Dict], output_path: Path, model_names: Sequence[str], video_list_file: Path) -> None:
    lines = [
        "# Whisper Sentence Split Comparison",
        "",
        f"- Generated at: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Video count: {len(videos)}",
        f"- Models: {', '.join(model_names)}",
        f"- Video list file: {video_list_file}",
        "",
        "## Notes",
        "",
        "- `raw_text`: direct Whisper output.",
        "- `segment_line_text`: one Whisper segment per line.",
        "- `enhanced_sentence_text`: merged using punctuation, pause, and minimum sentence length rules.",
        "",
    ]
    for item in videos:
        lines.extend([f"## Video: {item['video_name']}", "", f"- Audio extract seconds: {item['audio_extract_seconds']}", ""])
        for model_result in item["models"]:
            lines.extend(
                [
                    f"### Model: {model_result['model_name']}",
                    "",
                    f"- Transcribe seconds: {model_result['elapsed_seconds']}",
                    f"- Segment count: {model_result['segment_count']}",
                    f"- Enhanced sentence count: {model_result['enhanced_sentence_count']}",
                    "",
                    "Raw text:",
                    "```text",
                    model_result["raw_text"] or "(empty)",
                    "```",
                    "",
                    "Segment lines:",
                    "```text",
                    model_result["segment_line_text"] or "(empty)",
                    "```",
                    "",
                    "Enhanced sentences:",
                    "```text",
                    model_result["enhanced_sentence_text"] or "(empty)",
                    "```",
                    "",
                ]
            )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def build_summary_csv(videos: Sequence[Dict], output_path: Path) -> None:
    rows = [
        "video_name,model_name,audio_extract_seconds,transcribe_seconds,segment_count,enhanced_sentence_count,raw_chars"
    ]
    for item in videos:
        for model_result in item["models"]:
            rows.append(
                ",".join(
                    [
                        item["video_name"],
                        model_result["model_name"],
                        str(item["audio_extract_seconds"]),
                        str(model_result["elapsed_seconds"]),
                        str(model_result["segment_count"]),
                        str(model_result["enhanced_sentence_count"]),
                        str(len(model_result["raw_text"])),
                    ]
                )
            )
    output_path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected_videos = load_video_list(args.video_list_file, args.video_count)
    models = load_models(args.models, args.cache_dir, args.device)
    videos = []

    for index, video_name in enumerate(selected_videos, start=1):
        video_path = args.video_dir / video_name
        print(f"[{index}/{len(selected_videos)}] {video_name}", flush=True)
        if not video_path.exists():
            print("  missing, skip", flush=True)
            continue

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            audio_path = Path(tmp.name)
        try:
            audio_start = time.time()
            extract_audio(video_path, audio_path)
            audio_elapsed = round(time.time() - audio_start, 2)
            model_results = []
            for model_name in args.models:
                model_result = transcribe_with_model(model_name, models[model_name], audio_path, args.language)
                print(
                    f"  {model_name}: {model_result['elapsed_seconds']}s, "
                    f"segments={model_result['segment_count']}, "
                    f"enhanced={model_result['enhanced_sentence_count']}",
                    flush=True,
                )
                model_results.append(model_result)
            videos.append({"video_name": video_name, "audio_extract_seconds": audio_elapsed, "models": model_results})
        finally:
            audio_path.unlink(missing_ok=True)

    (args.output_dir / "comparison_results.json").write_text(json.dumps(videos, ensure_ascii=False, indent=2), encoding="utf-8")
    build_markdown_report(videos, args.output_dir / "comparison_report.md", args.models, args.video_list_file)
    build_summary_csv(videos, args.output_dir / "comparison_summary.csv")
    print(f"saved to {args.output_dir}")


if __name__ == "__main__":
    main()
