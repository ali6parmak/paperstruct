from __future__ import annotations

from paperstruct.geometry import bbox
from paperstruct.ingest import LinkAnnotation, Word
from paperstruct.schema import Link, SegmentType
from paperstruct.text import (
    compose_segment_text,
    group_words_into_blocks,
    group_words_into_lines,
    join_line_words,
)


def word(text: str, x0: float, y0: float, x1: float, y1: float, size: float = 10.0, **kwargs: object) -> Word:
    return Word(text=text, x0=x0, y0=y0, x1=x1, y1=y1, size=size, **kwargs)  # type: ignore[arg-type]


def test_group_words_into_lines_and_join_spacing() -> None:
    words = [
        word("World", 80, 0, 120, 10),
        word("Hello", 20, 0, 60, 10),
        word("next", 20, 20, 50, 30),
    ]
    lines = group_words_into_lines(words)
    assert [[w.text for w in line] for line in lines] == [["Hello", "World"], ["next"]]
    assert join_line_words(lines[0]) == "Hello World"


def test_compose_joins_wrapped_lines_and_repairs_dehyphenation() -> None:
    words = [
        word("exam-", 10, 0, 40, 10),
        word("ple", 10, 12, 30, 22),
        word("text", 10, 25, 40, 35),
        word("continues", 10, 38, 70, 48),
    ]
    text, links = compose_segment_text(words, segment_type=SegmentType.text)
    assert text == "example text continues"
    assert links == []


def test_compose_paragraph_break_and_cjk_spacing() -> None:
    words = [
        word("First", 10, 0, 40, 10),
        word("paragraph", 45, 0, 100, 10),
        word("second", 10, 45, 50, 55),
        word("中文", 10, 70, 30, 80),
        word("内容", 30, 70, 50, 80),
    ]
    text, _ = compose_segment_text(words)
    assert text == "First paragraph\n\nsecond\n\n中文内容"


def test_compose_code_preserves_lines() -> None:
    words = [word("def", 10, 0, 25, 10), word("f():", 30, 0, 55, 10), word("pass", 10, 12, 35, 22)]
    text, _ = compose_segment_text(words, segment_type=SegmentType.code)
    assert text == "def f():\npass"


def test_compose_creates_link_spans() -> None:
    words = [
        word("Visit", 10, 0, 35, 10),
        word("Example", 40, 0, 80, 10),
        word("now", 85, 0, 105, 10),
    ]
    links = [LinkAnnotation(bbox=bbox(40, 0, 80, 10), uri="https://example.com")]
    text, result = compose_segment_text(words, links)
    assert text == "Visit Example now"
    assert result == [Link(start=6, end=13, uri="https://example.com")]
    assert text[result[0].start : result[0].end] == "Example"


def test_compose_target_link_and_invalid_link_ignored() -> None:
    words = [word("Jump", 10, 0, 40, 10), word("here", 45, 0, 70, 10)]
    links = [
        LinkAnnotation(bbox=bbox(45, 0, 70, 10), target_page=3),
        LinkAnnotation(bbox=bbox(500, 500, 550, 550), uri="https://nowhere.example"),
    ]
    text, result = compose_segment_text(words, links)
    assert text == "Jump here"
    assert result == [Link(start=5, end=9, target_page=3)]


def test_group_words_into_blocks_splits_on_large_gap() -> None:
    words = [
        word("one", 10, 0, 30, 10),
        word("two", 10, 12, 30, 22),
        word("three", 10, 60, 40, 70),
    ]
    blocks = group_words_into_blocks(words)
    assert [["".join(w.text for w in b) for b in blocks]] == [["onetwo", "three"]]
