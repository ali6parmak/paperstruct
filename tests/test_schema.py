from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from paperstruct.schema import (
    SCHEMA_VERSION,
    AnalyzeOptions,
    BBox,
    ConvertFormat,
    ConvertOptions,
    Document,
    Link,
    Page,
    Segment,
    SegmentType,
)


def make_segment(**overrides: object) -> Segment:
    data: dict[str, object] = {
        "id": "p1-s0",
        "page": 1,
        "type": SegmentType.title,
        "bbox": BBox(x0=10, y0=10, x1=200, y1=30),
        "text": "A Title",
        "reading_order": 0,
    }
    data.update(overrides)
    return Segment(**data)  # type: ignore[arg-type]


def test_bbox_properties() -> None:
    box = BBox(x0=10, y0=20, x1=110, y1=70)
    assert box.width == 100
    assert box.height == 50
    assert box.area == 5000
    assert box.center == (60, 45)
    with pytest.raises(ValidationError):
        BBox(x0=100, y0=0, x1=50, y1=10)


def test_link_validation() -> None:
    assert Link(start=0, end=4, uri="https://example.com").uri == "https://example.com"
    assert Link(start=0, end=4, target_page=2).target_page == 2
    with pytest.raises(ValidationError):
        Link(start=2, end=2, uri="https://example.com")
    with pytest.raises(ValidationError):
        Link(start=0, end=2)


def test_document_structure_and_roundtrip() -> None:
    segment = make_segment()
    doc = Document(
        id="doc-1",
        filename="sample.pdf",
        pages=[Page(number=1, width=612, height=792, segments=[segment])],
        metadata={"pdf": {"title": "ignored"}},
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert doc.page_count == 1
    assert doc.title == "A Title"
    payload = json.loads(doc.model_dump_json())
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["page_count"] == 1
    assert payload["title"] == "A Title"
    restored = Document.model_validate(payload)
    assert restored.pages[0].segments[0].type is SegmentType.title


def test_document_validates_page_and_segment_invariants() -> None:
    with pytest.raises(ValidationError, match="numbered sequentially"):
        Document(pages=[Page(number=2, width=100, height=100, segments=[])])
    with pytest.raises(ValidationError, match="belongs to page"):
        Document(pages=[Page(number=1, width=100, height=100, segments=[make_segment(page=2)])])
    with pytest.raises(ValidationError, match="duplicate segment id"):
        Document(
            pages=[
                Page(
                    number=1,
                    width=100,
                    height=100,
                    segments=[make_segment(), make_segment(reading_order=1)],
                )
            ]
        )


def test_options_aliases_and_defaults() -> None:
    assert AnalyzeOptions().layout == "pp-doclayout-v4"
    assert AnalyzeOptions(layout="v4").layout == "pp-doclayout-v4"
    assert AnalyzeOptions(layout="offline").layout == "heuristic"
    assert AnalyzeOptions(ocr_lang=" FR ").ocr_lang == "fr"
    with pytest.raises(ValidationError):
        AnalyzeOptions(layout="magic")
    assert ConvertOptions(format="md").format is ConvertFormat.markdown
    assert ConvertOptions(format="htm").format is ConvertFormat.html
    assert ConvertOptions().embed_images is True
    assert ConvertOptions().include_page_furniture is False


def test_segment_confidence_bounds() -> None:
    with pytest.raises(ValidationError):
        make_segment(confidence=1.5)
    with pytest.raises(ValidationError):
        make_segment(level=9)
