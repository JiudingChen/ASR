import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Union

TERMINAL_PUNCT = "。！？!?；;"
SOFT_PUNCT = "，,、：:"
DEFAULT_DISCOURSE_STARTERS = (
    "那",
    "这",
    "再",
    "然后",
    "所以",
    "因为",
    "但是",
    "而且",
)


@dataclass
class SegmentLine:
    start: float
    end: float
    text: str


def normalize_text(text: str) -> str:
    return " ".join((text or "").strip().split())


def ensure_terminal_punct(text: str) -> str:
    text = normalize_text(text)
    if not text:
        return text
    if text[-1] in TERMINAL_PUNCT:
        return text
    if text[-1] in SOFT_PUNCT:
        return text[:-1] + "。"
    return text + "。"


def format_segments_per_line(segments: Sequence[Dict]) -> List[str]:
    lines: List[str] = []
    for seg in segments:
        text = normalize_text(seg.get("text", ""))
        if text:
            lines.append(text)
    return lines


def enhanced_sentence_split(
    segments: Sequence[Dict],
    *,
    pause_gap: float = 0.9,
    long_sentence_chars: int = 32,
    discourse_trigger_chars: int = 20,
    min_sentence_chars: int = 6,
    discourse_starters: Sequence[str] = DEFAULT_DISCOURSE_STARTERS,
    with_timestamps: bool = False,
) -> Union[List[str], List[SegmentLine]]:
    lines: List[SegmentLine] = []
    current_text = ""
    current_start = None
    current_end = None
    previous_end = None

    for seg in segments:
        text = normalize_text(seg.get("text", ""))
        if not text:
            continue

        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        gap = 0.0 if previous_end is None else max(0.0, start - previous_end)

        should_break = False
        if current_text:
            if current_text[-1] in TERMINAL_PUNCT:
                should_break = True
            elif gap >= pause_gap:
                should_break = True
            elif len(current_text) >= long_sentence_chars:
                should_break = True
            elif len(current_text) >= discourse_trigger_chars and any(
                text.startswith(prefix) for prefix in discourse_starters
            ):
                should_break = True

        if should_break and current_start is not None and current_end is not None:
            lines.append(
                SegmentLine(
                    start=current_start,
                    end=current_end,
                    text=ensure_terminal_punct(current_text),
                )
            )
            current_text = ""
            current_start = None
            current_end = None

        if not current_text:
            current_text = text
            current_start = start
            current_end = end
        else:
            current_text = f"{current_text}{text}"
            current_end = end

        previous_end = end

    if current_text and current_start is not None and current_end is not None:
        lines.append(
            SegmentLine(
                start=current_start,
                end=current_end,
                text=ensure_terminal_punct(current_text),
            )
        )

    merged: List[SegmentLine] = []
    for line in lines:
        text = normalize_text(line.text).strip("，,、:： ")
        if not text:
            continue
        text = ensure_terminal_punct(text)
        if merged and len(text) < min_sentence_chars:
            prev = merged[-1]
            merged[-1] = SegmentLine(
                start=prev.start,
                end=line.end,
                text=ensure_terminal_punct(f"{prev.text.rstrip('。！？!?；;')}{text}"),
            )
        else:
            merged.append(SegmentLine(start=line.start, end=line.end, text=text))

    if with_timestamps:
        return merged
    return [line.text for line in merged]


def render_asr_txt(raw_text: str, segment_lines: Sequence[str], enhanced_sentences: Sequence[str]) -> str:
    return "\n".join(
        [
            "===RAW_TEXT===",
            normalize_text(raw_text),
            "",
            "===SEGMENT_LINES===",
            *segment_lines,
            "",
            "===ENHANCED_SENTENCES===",
            *enhanced_sentences,
            "",
        ]
    )


def parse_asr_txt_sections(raw: str) -> Dict[str, str]:
    marker_re = re.compile(r"^===(RAW_TEXT|SEGMENT_LINES|ENHANCED_SENTENCES)===$", re.M)
    matches = list(marker_re.finditer(raw))
    if not matches:
        return {}
    sections: Dict[str, str] = {}
    for index, match in enumerate(matches):
        key = match.group(1)
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
        sections[key] = raw[start:end].strip()
    return sections
