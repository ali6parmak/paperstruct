from __future__ import annotations

from paperstruct.geometry import bbox
from paperstruct.ingest import PageData, Word
from paperstruct.layout import LayoutBox
from paperstruct.postprocess import assign_heading_levels, build_page
from paperstruct.schema import Document, SegmentType


def word(text: str, x0: float, y0: float, x1: float, y1: float, size: float = 10.0) -> Word:
    return Word(text=text, x0=x0, y0=y0, x1=x1, y1=y1, size=size)


def test_build_page_assigns_words_and_merges_reading_order() -> None:
    page = PageData(
        number=1,
        width=600,
        height=800,
        words=[
            word("Body", 60, 200, 90, 210),
            word("Title", 200, 60, 260, 90, size=24),
            word("text", 95, 200, 120, 210),
        ],
    )
    boxes = [
        LayoutBox(SegmentType.section_header, "doc_title", bbox(180, 50, 300, 100), 0.9, order=0),
        LayoutBox(SegmentType.text, "text", bbox(50, 190, 300, 230), 0.95, order=1),
    ]
    built = build_page(page, boxes, source="pp-doclayout-v4")
    segments = built.page.segments
    assert [s.reading_order for s in segments] == [0, 1]
    assert [s.id for s in segments] == ["p1-s0", "p1-s1"]
    assert segments[0].text == "Title"
    assert segments[0].source == "pp-doclayout-v4"
    assert segments[0].raw_label == "doc_title"
    assert segments[1].text == "Body text"
    assert segments[1].text_source == "pdf"


def test_build_page_keeps_orphan_words_as_text() -> None:
    page = PageData(
        number=1,
        width=600,
        height=800,
        words=[
            word("Covered", 60, 100, 120, 110),
            word("Missed", 60, 400, 110, 410),
            word("words", 115, 400, 160, 410),
        ],
    )
    boxes = [LayoutBox(SegmentType.text, "text", bbox(50, 90, 200, 130), 0.9, order=0)]
    built = build_page(page, boxes, source="pp-doclayout-v4")
    texts = [segment.text for segment in built.page.segments]
    assert texts[0] == "Covered"
    assert any(text == "Missed words" for text in texts)
    assert built.page.segments[-1].raw_label == "orphan-words"
    # All text preserved.
    assert " ".join(texts) == "Covered Missed words"


def test_build_page_attaches_table_html_and_uses_geometry_without_backend_order() -> None:
    from paperstruct.ingest import TableData

    table = TableData(
        bbox=bbox(50, 200, 500, 350),
        rows=[["A", "B"], ["1", "2"]],
        html="<table><thead><tr><th>A</th><th>B</th></tr></thead><tbody><tr><td>1</td><td>2</td></tr></tbody></table>",
        text="A\tB\n1\t2",
    )
    page = PageData(
        number=2,
        width=600,
        height=800,
        words=[word("Heading", 50, 80, 140, 100, size=18), word("A", 60, 210, 70, 220), word("B", 250, 210, 260, 220)],
        tables=[table],
    )
    boxes = [
        LayoutBox(SegmentType.text, "text", bbox(50, 300, 500, 350), 0.9),
        LayoutBox(SegmentType.title, "doc_title", bbox(40, 70, 200, 110), 0.9),
        LayoutBox(SegmentType.table, "table", bbox(45, 195, 510, 355), 0.9),
    ]
    built = build_page(page, boxes, source="heuristic")
    segments = built.page.segments
    assert [s.type for s in segments] == [SegmentType.title, SegmentType.table]
    assert segments[0].text == "Heading"
    assert segments[1].html == table.html
    assert segments[1].text == table.text


def test_build_page_strips_bullet_and_converts_to_list_item() -> None:
    page = PageData(
        number=1,
        width=600,
        height=800,
        words=[word("●", 50, 100, 60, 110), word("FORMULA", 65, 100, 130, 110)],
    )
    boxes = [LayoutBox(SegmentType.text, "text", bbox(40, 90, 200, 120), 0.9, order=0)]
    built = build_page(page, boxes, source="pp-doclayout-v4")
    segment = built.page.segments[0]
    assert segment.type is SegmentType.list_item
    assert segment.text == "FORMULA"


def test_build_page_drops_empty_text_and_keeps_picture() -> None:
    page = PageData(number=1, width=600, height=800, words=[])
    boxes = [
        LayoutBox(SegmentType.text, "text", bbox(10, 10, 100, 50), 0.9, order=0),
        LayoutBox(SegmentType.picture, "image", bbox(10, 100, 200, 300), 0.8, order=1),
        LayoutBox(SegmentType.formula, "display_formula", bbox(10, 400, 200, 450), 0.8, order=2),
    ]
    built = build_page(page, boxes, source="pp-doclayout-v4")
    assert [segment.type for segment in built.page.segments] == [SegmentType.picture]
    kept = build_page(page, boxes, source="pp-doclayout-v4", keep_empty_visual=True)
    assert [segment.type for segment in kept.page.segments] == [SegmentType.picture, SegmentType.formula]


def test_heading_levels_from_relative_sizes_and_title_promotion() -> None:
    page1 = PageData(
        number=1,
        width=600,
        height=800,
        words=[
            word("The", 100, 50, 130, 80, size=22),
            word("Title", 135, 50, 200, 80, size=22),
            word("Small", 50, 300, 110, 315, size=13),
        ],
    )
    page2 = PageData(number=2, width=600, height=800, words=[word("Big", 50, 100, 90, 120, size=18)])
    boxes1 = [
        LayoutBox(SegmentType.section_header, "paragraph_title", bbox(90, 40, 220, 90), 0.8, order=0),
        LayoutBox(SegmentType.section_header, "paragraph_title", bbox(40, 290, 130, 325), 0.8, order=1),
    ]
    boxes2 = [LayoutBox(SegmentType.section_header, "paragraph_title", bbox(40, 90, 110, 130), 0.8, order=0)]
    built1 = build_page(page1, boxes1, source="pp-doclayout-v4")
    built2 = build_page(page2, boxes2, source="pp-doclayout-v4")
    doc = Document(pages=[built1.page, built2.page])
    hints = {**built1.heading_sizes, **built2.heading_sizes}
    assign_heading_levels(doc, hints)
    first, small = doc.pages[0].segments
    second = doc.pages[1].segments[0]
    assert first.type is SegmentType.title and first.level == 1
    assert second.type is SegmentType.section_header and second.level == 2
    assert small.type is SegmentType.section_header and small.level == 3
