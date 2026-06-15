# ASR

Whisper-based ASR utilities for short-video transcription, sentence enhancement, and model comparison.

This repository is a cleaned, portable extraction of the ASR part of the LISA short-video project. It does not include raw videos, private datasets, or generated transcription corpora. What it does include is the code path that has already been used in practice:

1. extract audio from video with `ffmpeg`
2. transcribe with Whisper
3. keep Whisper `segments`
4. apply enhanced sentence splitting
5. export standardized per-video txt files for downstream modeling or manual review

## What Is Included

- `scripts/export_asr_enhanced_txt.py`
  - batch export to `video_id.txt`
  - writes three sections per file:
    - `===RAW_TEXT===`
    - `===SEGMENT_LINES===`
    - `===ENHANCED_SENTENCES===`
  - also writes `asr_index.csv`
- `scripts/compare_whisper_models.py`
  - compare `small`, `medium`, or other Whisper models on the same video list
  - outputs JSON, CSV, and Markdown reports
- `scripts/transcribe_videos_to_json.py`
  - simple batch JSON export of Whisper outputs
- `src/asr_tools/text_processing.py`
  - shared enhanced sentence splitting logic
- `docs/asr_method_cases.md`
  - method summary, practical conclusions, and representative cases

## Environment

Python 3.9+ is recommended.

Install Python dependencies:

```bash
pip install -r requirements.txt
```

You also need `ffmpeg` available on your system path.

Example on Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg
```

## Repository Layout

```text
ASR/
├── README.md
├── requirements.txt
├── scripts/
│   ├── compare_whisper_models.py
│   ├── export_asr_enhanced_txt.py
│   └── transcribe_videos_to_json.py
├── src/
│   └── asr_tools/
│       ├── __init__.py
│       └── text_processing.py
└── docs/
    └── asr_method_cases.md
```

## Run: Export Standardized ASR TXT

```bash
PYTHONPATH=src python scripts/export_asr_enhanced_txt.py \
  --video-dir /path/to/all_videos \
  --output-dir /path/to/asr_txt_enhanced_v1 \
  --model-size small \
  --device cuda:0
```

Optional arguments:

- `--index-csv /path/to/asr_index.csv`
- `--video-glob '*.mp4'`
- `--limit 100`
- `--overwrite`
- `--language zh`
- `--cache-dir ~/.cache/whisper`

Output txt format:

```text
===RAW_TEXT===
...

===SEGMENT_LINES===
...

===ENHANCED_SENTENCES===
...
```

## Run: Compare Whisper Models

Prepare a text file with one video filename per line, for example:

```text
7555787705843420476.mp4
7497139214658047241.mp4
```

Then run:

```bash
PYTHONPATH=src python scripts/compare_whisper_models.py \
  --video-dir /path/to/all_videos \
  --video-list-file examples/video_list.txt \
  --output-dir /path/to/compare_results \
  --models small medium \
  --video-count 8 \
  --device cuda:0
```

Outputs:

- `comparison_results.json`
- `comparison_summary.csv`
- `comparison_report.md`

## Run: Export Raw Whisper JSON

```bash
PYTHONPATH=src python scripts/transcribe_videos_to_json.py \
  --video-dir /path/to/all_videos \
  --video-list-file examples/video_list.txt \
  --output-dir /path/to/results \
  --model-size small \
  --device cuda:0
```

## Enhanced Sentence Splitting

The key engineering step in this repository is the sentence enhancement layer built on top of Whisper `segments`.

The current rules are:

1. split when the accumulated sentence already ends with a terminal punctuation mark
2. split when the pause between adjacent segments is at least `0.9s`
3. split when the accumulated sentence is already long enough, by default `>= 32` characters
4. split when the accumulated sentence is moderately long, by default `>= 20` characters, and the next segment starts with a discourse starter such as `那`, `这`, `再`, `然后`, `所以`, `因为`, `但是`, `而且`
5. merge very short sentences back into the previous one to avoid over-fragmentation
6. normalize sentence endings by appending `。` when needed

This makes the text much more usable for:

- manual inspection
- sentence-level feature extraction
- downstream video classification tasks

## Practical Notes

- In our internal tests, `small` and `medium` often produced similar usable structure after enhanced sentence splitting.
- Because of that, `small` was usually the default choice for large-scale export due to better throughput.
- The enhanced sentence layer often matters more than the raw segment count difference between Whisper models.

## What Is Not Included

- raw video files
- private labels or spreadsheets
- full exported ASR corpora
- downstream training artifacts

If you want to connect these ASR outputs to a downstream classifier, the usual practice is to read only the `ENHANCED_SENTENCES` block from each `video_id.txt` file.
