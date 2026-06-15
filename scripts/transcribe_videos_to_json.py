#!/usr/bin/env python3

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import List

import whisper


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch transcribe videos and save raw Whisper JSON outputs.")
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--video-list-file", type=Path, required=True, help="Text file with one video filename per line.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-size", default="small", choices=["tiny", "base", "small", "medium", "large"])
    parser.add_argument("--max-videos", type=int, default=0, help="0 means all videos in list.")
    parser.add_argument("--language", default="zh")
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".cache" / "whisper")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def load_video_list(video_list_file: Path, max_videos: int) -> List[str]:
    names = [line.strip() for line in video_list_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    return names[:max_videos] if max_videos > 0 else names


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
    model = whisper.load_model(args.model_size, device=args.device, download_root=str(args.cache_dir))
    video_names = load_video_list(args.video_list_file, args.max_videos)
    results = []

    for index, video_name in enumerate(video_names, start=1):
        video_path = args.video_dir / video_name
        row = {"video_name": video_name, "success": False}
        print(f"[{index}/{len(video_names)}] {video_name}", flush=True)
        if not video_path.exists():
            row["error"] = f"missing video: {video_path}"
            results.append(row)
            continue

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            audio_path = Path(tmp.name)
        start_time = time.time()
        try:
            extract_audio(video_path, audio_path)
            result = model.transcribe(str(audio_path), language=args.language, task="transcribe", fp16=False, verbose=None)
            row.update(
                {
                    "success": True,
                    "text": result.get("text", "").strip(),
                    "language": result.get("language", args.language),
                    "segments": result.get("segments", []),
                    "processing_time": round(time.time() - start_time, 2),
                }
            )
        except Exception as exc:  # noqa: BLE001
            row.update({"error": str(exc)[:500], "processing_time": round(time.time() - start_time, 2)})
        finally:
            audio_path.unlink(missing_ok=True)
        results.append(row)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_json = args.output_dir / f"transcription_results_{timestamp}.json"
    output_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved to {output_json}")


if __name__ == "__main__":
    main()
