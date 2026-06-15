# ASR Methods, Conclusions, and Representative Cases

## 1. Goal

The ASR workflow was built for short-video analysis where downstream modeling benefits from sentence-level text rather than raw token streams. The engineering target is not only to transcribe audio, but to produce sentence units that are readable, stable, and easy to use in later feature construction.

## 2. Current Workflow

### 2.1 Audio Extraction

- Tool: `ffmpeg`
- Audio format: mono, `16kHz`, PCM wav
- Purpose: keep Whisper input stable across videos

### 2.2 Whisper Transcription

- Tested models: `small`, `medium`
- Current large-scale default: `small`
- Raw Whisper outputs retained:
  - full `text`
  - per-segment `segments`

### 2.3 Three-Level Text Output

Each processed video can be exported into one txt file with three sections:

1. `RAW_TEXT`
2. `SEGMENT_LINES`
3. `ENHANCED_SENTENCES`

This keeps the pipeline both auditable and practical. `RAW_TEXT` is useful for quick inspection, `SEGMENT_LINES` preserves Whisper-native boundaries, and `ENHANCED_SENTENCES` is the version typically consumed downstream.

## 3. How Segment Lines Are Produced

Whisper returns a `segments` list. Each segment usually contains:

- `start`
- `end`
- `text`

`SEGMENT_LINES` is simply the cleaned segment text written one line per segment. No second-pass semantic merging happens at this stage.

## 4. How Enhanced Sentence Splitting Works

Enhanced sentence splitting is a second-pass rule layer on top of Whisper `segments`.

### 4.1 Break Conditions

A new sentence is triggered when any of the following holds:

1. the accumulated text already ends with terminal punctuation such as `。！？!?；;`
2. the pause between adjacent segments is at least `0.9s`
3. the accumulated text is already long enough, default `>= 32` characters
4. the accumulated text is moderately long, default `>= 20` characters, and the next segment starts with discourse starters such as `那`, `这`, `再`, `然后`, `所以`, `因为`, `但是`, `而且`

### 4.2 Merge and Cleanup Rules

- segment text is normalized before merging
- short lines are merged back to avoid too many tiny fragments
- sentence endings are standardized by adding `。` when needed
- soft punctuation such as `，` is normalized into a stable sentence ending when a split is finalized

## 5. Why This Matters

Raw Whisper text is often a single long block. That is usable for reading, but much less suitable for sentence-level modeling. After enhancement, the text becomes closer to sentence units that can support:

- sentence embeddings
- sentence count and sentence length statistics
- sentence-level keyword matching
- human review of ad-like language patterns

## 6. Practical Conclusion from Existing Tests

### 6.1 `small` vs `medium`

The two models often showed mixed wins on individual samples. In other words, there was no universally dominant model across the tested Chinese short-video set.

The practical conclusion was:

- `small` is usually a good default for full-scale export
- `medium` may improve wording on some cases, but not consistently enough to justify becoming the universal default
- once enhanced sentence splitting is applied, structural differences between the two models often become smaller

### 6.2 Engineering Takeaway

For this workflow, the sentence enhancement layer is often more important than small changes in raw Whisper segmentation.

## 7. Representative Cases

The following examples are representative descriptions of patterns seen during testing. The raw videos are intentionally not included in this public repository.

### Case A: Brand Spoken Ad

Typical pattern:

- mentions brand names repeatedly
- contains event or campaign information
- often includes strong endorsement language

Raw Whisper output is usually one long paragraph. After enhancement, the content is separated into clearer units such as:

- brand introduction
- event description
- promotional positioning
- call-back or future expectation

This structure is much easier to inspect and later transform into sentence-level features.

### Case B: Long Conversational Speech

Typical pattern:

- dense oral speech
- weak punctuation cues
- frequent topic shifts

In this case, raw text is difficult to use directly. Enhanced splitting helps by turning a long spoken stream into stable shorter units. Even when the wording is noisy, sentence count and average sentence length become much more meaningful.

### Case C: Noisy Spoken Content

Typical pattern:

- rapid speech
- background noise
- repeated fragments
- unstable raw segment counts across models

A useful observation here is that `small` and `medium` may produce noticeably different segment counts, while the final enhanced sentence counts remain much closer. That is exactly the normalization benefit of the second-pass rule layer.

### Case D: Mixed Chinese and English

Typical pattern:

- song lyrics
- slogan-like fragments
- code-switching between Chinese and English

Enhanced splitting does not fully solve recognition ambiguity, but it still improves sentence boundaries and readability.

### Case E: Very Short or Low-Information Audio

Typical pattern:

- one short subtitle-like phrase
- minimal spoken content

These examples do not contribute much semantic value, but standardized export still helps because the pipeline can explicitly mark them as low-information samples.

## 8. Suggested Usage in Downstream Tasks

If you are building a downstream classifier, a good practical convention is:

1. read `ENHANCED_SENTENCES`
2. treat each line as one sentence unit
3. construct sentence-level text features from those lines
4. keep `RAW_TEXT` and `SEGMENT_LINES` only for auditing and error analysis

## 9. Summary

The current ASR solution is best understood as a complete engineering chain:

1. video to audio
2. audio to Whisper text and segments
3. segments to enhanced sentence units
4. sentence units to reusable structured txt outputs

That chain is already strong enough for batch transcription, model comparison, manual review, and sentence-level downstream modeling.
