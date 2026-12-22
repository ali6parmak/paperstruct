"""Canonical, versioned Paperstruct document schema.

Coordinate system
-----------------
Every bounding box is in PDF points (1/72 inch), with the origin at the top-left
of the *visual* page: ``x0`` grows to the right and ``y0`` grows downward.
``Page.width`` and ``Page.height`` are the visual page dimensions in points.
This matches raster coordinates after normalising by rendered image size and
keeps consumers free of PDF bottom-left coordinate conversions.

Reading order is zero-based within a page. Pages are always ordered 1..N.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator

SCHEMA_VERSION = "1.0"


def utc_now() -> datetime:
    return datetime.now(UTC)


class SegmentType(StrEnum):
    """Layout categories. Covers DocLayNet classes plus common extras."""

    title = "title"  # pyright: ignore[reportAssignmentType]
    section_header = "section_header"
    text = "text"
    list_item = "list_item"
    table = "table"
    picture = "picture"
    caption = "caption"
    formula = "formula"
    footnote = "footnote"
    page_header = "page_header"
    page_footer = "page_footer"
    code = "code"
    document_index = "document_index"
    form = "form"
    checkbox_selected = "checkbox_selected"
    checkbox_unselected = "checkbox_unselected"
    key_value_region = "key_value_region"
    other = "other"


HEADING_TYPES = frozenset({SegmentType.title, SegmentType.section_header})
#: Types whose box may carry text extracted from the text layer or OCR.
TEXT_BEARING_TYPES = frozenset(
    {
        SegmentType.title,
        SegmentType.section_header,
        SegmentType.text,
        SegmentType.list_item,
        SegmentType.table,
        SegmentType.caption,
        SegmentType.formula,
        SegmentType.footnote,
        SegmentType.page_header,
        SegmentType.page_footer,
        SegmentType.code,
        SegmentType.document_index,
        SegmentType.form,
        SegmentType.checkbox_selected,
        SegmentType.checkbox_unselected,
        SegmentType.key_value_region,
        SegmentType.other,
    }
)
#: Segments that stay useful even when no text could be assigned.
VISUAL_TYPES = frozenset({SegmentType.picture, SegmentType.table, SegmentType.formula})

OcrMode = Literal["auto", "always", "never"]
TableModelMode = Literal["auto", "always", "never"]
LayoutName = Literal["pp-doclayout-v4", "heuristic"]
TextSource = Literal["pdf", "ocr", "none"]


class BBox(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    x0: float
    y0: float
    x1: float
    y1: float

    @model_validator(mode="after")
    def _validate_order(self) -> BBox:
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError("bbox requires x1 >= x0 and y1 >= y0")
        return self

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)


class Link(BaseModel):
    """A link inside ``Segment.text``. Offsets are Python string indices ``[start, end)``."""

    model_config = ConfigDict(extra="forbid")

    start: int = Field(ge=0)
    end: int = Field(gt=0)
    uri: str | None = None
    target_page: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _validate(self) -> Link:
        if self.end <= self.start:
            raise ValueError("link end must be greater than start")
        if not self.uri and self.target_page is None:
            raise ValueError("link requires uri or target_page")
        return self


class Segment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    page: int = Field(ge=1)
    type: SegmentType
    bbox: BBox
    text: str = ""
    html: str | None = None
    latex: str | None = None
    reading_order: int = Field(default=0, ge=0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    source: str = "layout"
    raw_label: str | None = None
    text_source: TextSource = "none"
    level: int | None = Field(default=None, ge=1, le=6)
    links: list[Link] = Field(default_factory=list)


class Page(BaseModel):
    model_config = ConfigDict(extra="forbid")

    number: int = Field(ge=1)
    width: float = Field(gt=0)
    height: float = Field(gt=0)
    rotation: int = 0
    image: str | None = None
    ocr_used: bool = False
    segments: list[Segment] = Field(default_factory=list)


class TocEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    page: int = Field(ge=1)
    level: int = Field(default=1, ge=1)


class AnalysisInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: str
    model: str | None = None
    device: str | None = None
    duration_ms: int = 0
    ocr_pages: list[int] = Field(default_factory=list)
    table_model: str | None = None
    warnings: list[str] = Field(default_factory=list)


class Document(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    filename: str = "document.pdf"
    metadata: dict[str, Any] = Field(default_factory=dict)
    toc: list[TocEntry] = Field(default_factory=list)
    pages: list[Page] = Field(default_factory=list)
    analysis: AnalysisInfo | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="before")
    @classmethod
    def _ignore_computed_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return {key: value for key, value in data.items() if key not in {"page_count", "title"}}
        return data

    @computed_field  # type: ignore[prop-decorator]
    @property
    def page_count(self) -> int:
        return len(self.pages)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def title(self) -> str | None:
        raw = self.metadata.get("title")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        for page in self.pages:
            for segment in sorted(page.segments, key=lambda item: item.reading_order):
                if segment.type is SegmentType.title and segment.text.strip():
                    return segment.text.strip().splitlines()[0]
        return None

    @model_validator(mode="after")
    def _validate_structure(self) -> Document:
        seen: set[str] = set()
        for expected, page in enumerate(self.pages, start=1):
            if page.number != expected:
                raise ValueError(f"pages must be numbered sequentially; expected {expected}, got {page.number}")
            for segment in page.segments:
                if segment.page != page.number:
                    raise ValueError(
                        f"segment {segment.id!r} belongs to page {segment.page}, nested under page {page.number}"
                    )
                if segment.id in seen:
                    raise ValueError(f"duplicate segment id {segment.id!r}")
                seen.add(segment.id)
        return self


class AnalyzeOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    layout: LayoutName = "pp-doclayout-v4"
    ocr: OcrMode = "auto"
    ocr_lang: str = "auto"
    tables: bool = True
    table_model: TableModelMode = "auto"
    formulas: bool = True

    @field_validator("layout", mode="before")
    @classmethod
    def _alias_layout(cls, value: Any) -> Any:
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"v4", "pp-doclayoutv4", "pp_doclayout_v4", "auto", "default"}:
                return "pp-doclayout-v4"
            if normalized in {"pdf", "none", "offline"}:
                return "heuristic"
        return value

    @field_validator("ocr_lang")
    @classmethod
    def _normalize_lang(cls, value: str) -> str:
        return value.strip().lower() or "auto"

    @field_validator("table_model", mode="before")
    @classmethod
    def _alias_table_model(cls, value: Any) -> Any:
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"off", "none", "geometry", "digital"}:
                return "never"
            if normalized in {"fallback", "automatic"}:
                return "auto"
            if normalized in {"force", "model", "on"}:
                return "always"
        return value


class ConvertFormat(StrEnum):
    markdown = "markdown"
    html = "html"
    json = "json"
    zip = "zip"


class ConvertOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: ConvertFormat = ConvertFormat.markdown
    toc: bool = False
    embed_images: bool = True
    include_page_furniture: bool = False
    image_dpi: int = Field(default=200, ge=72, le=400)

    @field_validator("format", mode="before")
    @classmethod
    def _alias_format(cls, value: Any) -> Any:
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized == "md":
                return "markdown"
            if normalized in {"htm", "xhtml"}:
                return "html"
        return value
