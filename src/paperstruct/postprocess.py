"""Turn backend boxes plus PDF words/tables into ordered, text-bearing segments."""

from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import median

from paperstruct.geometry import BBox, clamp_bbox, contains_point, overlap_fraction, reading_order_cuts
from paperstruct.ingest import PageData, TableData, Word
from paperstruct.layout import LayoutBox
from paperstruct.schema import (
    HEADING_TYPES,
    VISUAL_TYPES,
    Document,
    Link,
    Page,
    Segment,
    SegmentType,
    TextSource,
)
from paperstruct.text import (
    compose_segment_text,
    group_words_into_blocks,
    median_word_size,
    union_words,
)


@dataclass(slots=True)
class BuiltPage:
    page: Page
    heading_sizes: dict[str, float]
    warnings: list[str]


@dataclass(slots=True)
class _Candidate:
    type: SegmentType
    raw_label: str
    bbox: BBox
    confidence: float | None
    source: str
    words: list[Word]
    html: str | None = None
    text_override: str | None = None
    table_text: str | None = None
    order_hint: int | None = None


def _match_tables(
    segments: list[_Candidate],
    tables: list[TableData],
    warnings: list[str],
) -> None:
    table_segments = [segment for segment in segments if segment.type is SegmentType.table]
    if not table_segments:
        return
    per_segment: dict[int, list[TableData]] = {id(segment): [] for segment in table_segments}
    for table in tables:
        best_segment: _Candidate | None = None
        best_score = 0.0
        for segment in table_segments:
            inside = overlap_fraction(table.bbox, segment.bbox)
            if (inside > 0.5 or contains_point(segment.bbox, *table.bbox.center)) and inside > best_score:
                best_score = inside
                best_segment = segment
        if best_segment is not None:
            per_segment[id(best_segment)].append(table)
    for segment in table_segments:
        matched = per_segment[id(segment)]
        if matched:
            segment.html = "\n".join(table.html for table in matched if table.html) or None
            segment.table_text = "\n\n".join(table.text for table in matched if table.text)
        elif segment.html is None:
            warnings.append("A table region had no detected table grid; using its text as fallback.")
    _ = warnings


def _assign_words_to_candidates(
    candidates: list[_Candidate],
    words: list[Word],
    page_width: float,
    page_height: float,
) -> list[_Candidate]:
    searchable = [candidate for candidate in candidates if candidate.type is not SegmentType.picture]
    orphan_words: list[Word] = []
    for word in words:
        word_box = word.bbox
        center_x, center_y = word_box.center
        best: _Candidate | None = None
        best_key: tuple[float, int, float, int] | None = None
        for index, candidate in enumerate(searchable):
            center_in = contains_point(candidate.bbox, center_x, center_y)
            overlap = overlap_fraction(word_box, candidate.bbox)
            if overlap < 0.2 and not center_in:
                continue
            key = (overlap, 1 if center_in else 0, -candidate.bbox.area, -index)
            if best_key is None or key > best_key:
                best_key = key
                best = candidate
        if best is None:
            orphan_words.append(word)
        else:
            best.words.append(word)

    if orphan_words:
        # Preserve text the layout model missed by adding plain text blocks.
        for block in group_words_into_blocks(orphan_words):
            box = clamp_bbox(union_words(block), page_width, page_height)
            candidates.append(
                _Candidate(
                    type=SegmentType.text,
                    raw_label="orphan-words",
                    bbox=box,
                    confidence=None,
                    source="pdf-text",
                    words=list(block),
                )
            )
    return candidates


def _candidate_order(candidates: list[_Candidate]) -> list[int]:
    """Use backend reading order when present, otherwise geometry."""
    if candidates and all(candidate.order_hint is not None for candidate in candidates):
        return sorted(range(len(candidates)), key=lambda i: (candidates[i].order_hint, i))
    # If only some have hints (e.g. orphans added), use hints as primary and
    # compute geometric order for the whole set only when no hint exists.
    if any(candidate.order_hint is not None for candidate in candidates):
        unassigned = [i for i, candidate in enumerate(candidates) if candidate.order_hint is None]
        if not unassigned:
            return sorted(range(len(candidates)), key=lambda i: (candidates[i].order_hint, i))
    return reading_order_cuts([candidate.bbox for candidate in candidates])


def build_page(
    page: PageData,
    boxes: list[LayoutBox],
    *,
    source: str,
    warnings: list[str] | None = None,
    keep_empty_visual: bool = False,
) -> BuiltPage:
    """Build a canonical ``Page`` from backend boxes and ingested page data."""
    collected_warnings = warnings if warnings is not None else []
    candidates: list[_Candidate] = []
    for box in boxes:
        clamped = clamp_bbox(box.bbox, page.width, page.height)
        if clamped.width <= 0.1 or clamped.height <= 0.1:
            continue
        candidates.append(
            _Candidate(
                type=box.type,
                raw_label=box.raw_label,
                bbox=clamped,
                confidence=box.confidence,
                source=source,
                words=[],
                order_hint=box.order,
            )
        )

    # Preserve backend order on boxes before words are assigned; geometry is
    # used for heuristic backends where order_hint is None.
    order_indices = _candidate_order(candidates)
    candidates = [candidates[i] for i in order_indices]
    # Drop order hints after ordering so later orphan appends stay append-only.
    for candidate in candidates:
        candidate.order_hint = None

    _match_tables(candidates, page.tables, collected_warnings)
    candidates = _assign_words_to_candidates(candidates, page.words, page.width, page.height)

    built: list[_Candidate] = []
    pending_links: dict[int, list[Link]] = {}
    for candidate in candidates:
        text, links = compose_segment_text(candidate.words, page.links, segment_type=candidate.type)
        if candidate.type is SegmentType.table and candidate.table_text:
            text = candidate.table_text
        if candidate.type in {SegmentType.text, SegmentType.list_item} and text.lstrip()[:1] in {
            "•",
            "●",
            "▪",
            "◦",
            "‣",
        }:
            candidate.type = SegmentType.list_item
            candidate.raw_label = f"{candidate.raw_label}:list_item"
            text = re.sub(r"^\s*[•●▪◦‣]\s*", "", text)
            links = []
        if not text.strip() and candidate.type in VISUAL_TYPES:
            if candidate.type is SegmentType.picture or (keep_empty_visual and candidate.type is SegmentType.formula):
                built.append(candidate)
            continue
        if not text.strip():
            continue
        # Re-run link extraction against the final (possibly table) text only
        # when the text came from words; table TSV has no reliable spans.
        if candidate.type is SegmentType.table and candidate.table_text:
            links = []
        candidate.text_override = text
        built.append(candidate)
        pending_links[id(candidate)] = links

    segments: list[Segment] = []
    heading_sizes: dict[str, float] = {}
    for order, candidate in enumerate(built):
        segment_id = f"p{page.number}-s{order}"
        if candidate.words and all(word.source == "ocr" for word in candidate.words):
            text_source: TextSource = "ocr"
        elif candidate.words:
            text_source = "pdf"
        else:
            text_source = "none"
        segment = Segment(
            id=segment_id,
            page=page.number,
            type=candidate.type,
            bbox=candidate.bbox,
            text=candidate.text_override or "",
            html=candidate.html if candidate.type is SegmentType.table else None,
            reading_order=order,
            confidence=candidate.confidence,
            source=candidate.source,
            raw_label=candidate.raw_label,
            text_source=text_source,
            links=pending_links.pop(id(candidate), []),
        )
        segments.append(segment)
        if segment.type in HEADING_TYPES and candidate.words:
            heading_sizes[segment_id] = median_word_size(candidate.words, weighted=True)
    return BuiltPage(
        page=Page(
            number=page.number,
            width=page.width,
            height=page.height,
            rotation=page.rotation,
            ocr_used=page.ocr_used,
            segments=segments,
        ),
        heading_sizes=heading_sizes,
        warnings=collected_warnings,
    )


def assign_heading_levels(document: Document, size_hints: dict[str, float]) -> None:
    """Assign 1..6 levels to headings from relative font sizes (titles are H1)."""
    # Some layout models label document titles as paragraph/section headings.
    # Promote a clearly larger first-page top heading when no title was found.
    has_title = any(s.type is SegmentType.title for page in document.pages for s in page.segments)
    if not has_title and document.pages:
        first_page = document.pages[0]
        first_headings = sorted(
            (s for s in first_page.segments if s.type is SegmentType.section_header),
            key=lambda s: s.reading_order,
        )
        if first_headings:
            candidate = first_headings[0]
            candidate_size = size_hints.get(candidate.id)
            heading_sizes = [size_hints[s.id] for s in first_headings if s.id in size_hints]
            if (
                candidate_size is not None
                and candidate.bbox.y0 < first_page.height * 0.35
                and heading_sizes
                and candidate_size >= max(heading_sizes) - 0.5
                and (len(heading_sizes) == 1 or candidate_size >= median(heading_sizes) * 1.1)
            ):
                candidate.type = SegmentType.title
    hints = [
        size_hints[s.id]
        for page in document.pages
        for s in page.segments
        if s.type is SegmentType.section_header and s.id in size_hints
    ]
    if not hints:
        for page in document.pages:
            for segment in page.segments:
                if segment.type is SegmentType.title:
                    segment.level = 1
                elif segment.type is SegmentType.section_header:
                    segment.level = 2
        return
    rounded_sizes = sorted({round(hint * 2) / 2 for hint in hints}, reverse=True)
    rank_by_size = {size: rank for rank, size in enumerate(rounded_sizes)}
    for page in document.pages:
        for segment in page.segments:
            if segment.type is SegmentType.title:
                segment.level = 1
            elif segment.type is SegmentType.section_header:
                hint = size_hints.get(segment.id)
                rank = rank_by_size.get(round(hint * 2) / 2, 0) if hint is not None else 0
                segment.level = min(6, 2 + rank)
