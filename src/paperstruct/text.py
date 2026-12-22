"""Word grouping and clean text assembly shared by layout backends and postprocessing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import median

from paperstruct.geometry import BBox, bbox, overlap_fraction
from paperstruct.ingest import LinkAnnotation, Word
from paperstruct.schema import Link, SegmentType

_BULLET_RE = re.compile(r"^(?:[•●▪◦‣·\-–—*]|\(?[0-9]{1,2}[.)]|\(?[a-zA-Z][.)])$")


def is_cjk(char: str) -> bool:
    if not char:
        return False
    code = ord(char)
    return (
        0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
        or 0x20000 <= code <= 0x2FA1F
    )


def word_bbox(words: list[Word]) -> BBox:
    return BBox(
        x0=min(w.x0 for w in words),
        y0=min(w.y0 for w in words),
        x1=max(w.x1 for w in words),
        y1=max(w.y1 for w in words),
    )


def median_word_size(words: list[Word], *, weighted: bool = False) -> float:
    if not words:
        return 10.0
    if weighted:
        expanded: list[float] = []
        for word in words:
            expanded.extend([word.size] * max(1, min(len(word.text), 20)))
        return float(median(expanded)) if expanded else 10.0
    return float(median(word.size for word in words))


def group_words_into_lines(words: list[Word] | tuple[Word, ...]) -> list[list[Word]]:
    """Cluster words into visual lines, top to bottom and left to right."""
    if not words:
        return []
    lines: list[list[Word]] = []
    for word in sorted(words, key=lambda w: (w.y0, w.x0, w.y1)):
        placed = False
        for line in reversed(lines[-8:]):
            top = min(w.y0 for w in line)
            bottom = max(w.y1 for w in line)
            overlap = min(bottom, word.y1) - max(top, word.y0)
            min_height = max(1e-6, min(bottom - top, word.height))
            line_center = (top + bottom) / 2
            word_center = (word.y0 + word.y1) / 2
            if overlap >= 0.45 * min_height or abs(word_center - line_center) <= 0.3 * max(
                bottom - top, word.height
            ):
                line.append(word)
                placed = True
                break
        if not placed:
            lines.append([word])
    for line in lines:
        line.sort(key=lambda w: (w.x0, w.y0))
    lines.sort(key=lambda line: (min(w.y0 for w in line), min(w.x0 for w in line)))
    return lines


def _gap_space(prev: Word, current: Word) -> bool:
    gap = current.x0 - prev.x1
    size = max(prev.size, current.size, 1.0)
    if is_cjk(prev.text[-1:]) and is_cjk(current.text[:1]):
        return gap > 0.65 * size
    return gap > 0.16 * size


def join_line_words(words: list[Word]) -> str:
    """Join words on one visual line with sensible spacing."""
    ordered = sorted(words, key=lambda w: (w.x0, w.y0))
    parts: list[str] = []
    for index, word in enumerate(ordered):
        if index and _gap_space(ordered[index - 1], word):
            parts.append(" ")
        parts.append(word.text)
    return "".join(parts)


def line_text(line: list[Word]) -> str:
    return join_line_words(line)


def is_list_marker(word: Word) -> bool:
    return bool(_BULLET_RE.match(word.text.strip()))


@dataclass(slots=True)
class _WordSpan:
    word: Word
    start: int
    end: int


def _line_bounds(line: list[Word]) -> tuple[float, float, float]:
    top = min(w.y0 for w in line)
    bottom = max(w.y1 for w in line)
    return top, bottom, max(median_word_size(line), 1.0)


def compose_segment_text(
    words: list[Word],
    links: list[LinkAnnotation] | None = None,
    *,
    segment_type: SegmentType = SegmentType.text,
) -> tuple[str, list[Link]]:
    """Turn assigned words into clean text plus link spans.

    Paragraph breaks are inferred from vertical gaps; wrapped lines are joined
    with a space (or no space for CJK), and lower-case hyphenated line breaks
    are repaired. ``code`` segments preserve newlines.
    """
    if not words:
        return "", []
    lines = group_words_into_lines(words)
    buffer = ""
    spans: list[_WordSpan] = []
    previous_line_bottom: float | None = None
    previous_line_height: float = 10.0
    previous_word: Word | None = None

    for line_index, line in enumerate(lines):
        top, _bottom, line_height = _line_bounds(line)
        is_code = segment_type is SegmentType.code
        paragraph_break = False
        if previous_line_bottom is not None:
            gap = top - previous_line_bottom
            paragraph_break = gap > 1.15 * max(previous_line_height, line_height)

        for word_index, word in enumerate(line):
            if line_index == 0 and word_index == 0:
                separator = ""
            elif word_index == 0:
                if is_code:
                    separator = "\n"
                elif paragraph_break:
                    separator = "\n\n"
                elif buffer.endswith("-") and word.text[:1].islower():
                    # Dehyphenate lower-case wrapped words.
                    buffer = buffer[:-1]
                    if spans and spans[-1].end > len(buffer):
                        spans[-1].end = max(spans[-1].start, len(buffer))
                    separator = ""
                elif is_cjk(buffer[-1:]) and is_cjk(word.text[:1]):
                    separator = ""
                else:
                    separator = " "
            else:
                separator = " " if _gap_space(line[word_index - 1], word) else ""
            start = len(buffer) + len(separator)
            buffer += separator + word.text
            spans.append(_WordSpan(word=word, start=start, end=start + len(word.text)))
            previous_word = word

        if previous_word is not None:
            previous_line_bottom = max(w.y1 for w in line)
            previous_line_height = line_height

    text = buffer.strip()
    if not text:
        return "", []
    # Leading whitespace is never added, but guard for safety.
    shift = len(buffer) - len(buffer.lstrip())
    if shift:
        spans = [_WordSpan(s.word, max(0, s.start - shift), max(0, s.end - shift)) for s in spans]
    length = len(text)

    output_links: list[Link] = []
    seen: set[tuple[int, int, str | None, int | None]] = set()
    for annotation in links or []:
        matched = [
            span
            for span in spans
            if span.end > span.start
            and (
                overlap_fraction(span.word.bbox, annotation.bbox) >= 0.5
                or (
                    annotation.bbox.x0 <= span.word.x0 <= annotation.bbox.x1
                    and annotation.bbox.y0 <= span.word.y0 <= annotation.bbox.y1
                )
            )
        ]
        if not matched:
            continue
        start = min(span.start for span in matched)
        end = max(span.end for span in matched)
        start = max(0, min(start, length))
        end = max(start, min(end, length))
        if end <= start or not text[start:end].strip():
            continue
        # Trim whitespace at link boundaries.
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if end <= start:
            continue
        key = (start, end, annotation.uri, annotation.target_page)
        if key in seen:
            continue
        seen.add(key)
        output_links.append(
            Link(start=start, end=end, uri=annotation.uri, target_page=annotation.target_page)
        )
    output_links.sort(key=lambda link: (link.start, link.end))
    # Drop overlapping links, keeping the first.
    filtered: list[Link] = []
    last_end = -1
    for link in output_links:
        if link.start < last_end:
            continue
        filtered.append(link)
        last_end = link.end
    return text, filtered


def group_words_into_blocks(
    words: list[Word],
    *,
    max_gap_factor: float = 0.9,
) -> list[list[Word]]:
    """Group words into paragraph-like blocks separated by larger vertical gaps."""
    lines = group_words_into_lines(words)
    if not lines:
        return []
    blocks: list[list[Word]] = []
    current: list[Word] = []
    previous_bottom: float | None = None
    previous_height = 10.0
    for line in lines:
        top = min(w.y0 for w in line)
        bottom = max(w.y1 for w in line)
        height = max(bottom - top, 1.0)
        if current and previous_bottom is not None:
            gap = top - previous_bottom
            if gap > max_gap_factor * max(previous_height, height):
                blocks.append(current)
                current = []
        current.extend(line)
        previous_bottom = bottom
        previous_height = height
    if current:
        blocks.append(current)
    return blocks


def union_words(words: list[Word]) -> BBox:
    return bbox(
        min(w.x0 for w in words),
        min(w.y0 for w in words),
        max(w.x1 for w in words),
        max(w.y1 for w in words),
    )
