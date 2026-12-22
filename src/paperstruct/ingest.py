"""PDF ingestion: validation, text words, tables, links, outline and metadata."""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import pdfplumber
from pypdf import PdfReader

from paperstruct.errors import InvalidPdfError, TooManyPagesError
from paperstruct.geometry import BBox, bbox, clamp_bbox
from paperstruct.schema import TocEntry
from paperstruct.tables import clean_table_rows, table_to_html, table_to_tsv

logger = logging.getLogger(__name__)

PDF_HEADER = b"%PDF-"


@dataclass(slots=True)
class Word:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    size: float = 10.0
    fontname: str = ""
    source: Literal["pdf", "ocr"] = "pdf"
    confidence: float | None = None

    @property
    def bbox(self) -> BBox:
        return BBox(x0=self.x0, y0=self.y0, x1=self.x1, y1=self.y1)

    @property
    def height(self) -> float:
        return max(self.y1 - self.y0, 1e-6)

    @property
    def width(self) -> float:
        return max(self.x1 - self.x0, 1e-6)


@dataclass(slots=True)
class TableData:
    bbox: BBox
    rows: list[list[str]]
    html: str
    text: str


@dataclass(slots=True)
class LinkAnnotation:
    bbox: BBox
    uri: str | None = None
    target_page: int | None = None


@dataclass(slots=True)
class PageData:
    number: int
    width: float
    height: float
    rotation: int = 0
    words: list[Word] = field(default_factory=list)
    tables: list[TableData] = field(default_factory=list)
    links: list[LinkAnnotation] = field(default_factory=list)
    ocr_used: bool = False

    @property
    def text(self) -> str:
        return " ".join(word.text for word in self.words)

    def with_words(self, words: list[Word], *, ocr_used: bool) -> PageData:
        """Return a working copy with different words (used after OCR)."""
        return replace(self, words=words, ocr_used=ocr_used)


@dataclass(slots=True)
class IngestedDocument:
    pages: list[PageData]
    metadata: dict[str, object] = field(default_factory=dict)
    toc: list[TocEntry] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_pdf_file(path: str | Path, *, max_pages: int | None = None) -> int:
    """Validate that ``path`` is a readable PDF and return its page count."""
    file_path = Path(path)
    try:
        with file_path.open("rb") as handle:
            head = handle.read(1024)
    except OSError as exc:
        raise InvalidPdfError(f"Cannot read PDF: {exc}") from exc
    if PDF_HEADER not in head:
        raise InvalidPdfError("File is not a PDF (missing %PDF- header).")
    try:
        reader = PdfReader(str(file_path), strict=False)
    except Exception as exc:  # pypdf raises several exception types for malformed PDFs
        raise InvalidPdfError(f"Could not parse PDF: {exc}") from exc
    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
        except Exception as exc:
            raise InvalidPdfError("PDF is encrypted and cannot be opened.") from exc
        if not decrypted:
            raise InvalidPdfError("PDF is encrypted and requires a password.")
    try:
        page_count = len(reader.pages)
    except Exception as exc:
        raise InvalidPdfError(f"Could not read PDF pages: {exc}") from exc
    if page_count < 1:
        raise InvalidPdfError("PDF has no pages.")
    if max_pages is not None and page_count > max_pages:
        raise TooManyPagesError(
            f"PDF has {page_count} pages; the configured limit is {max_pages}.",
            detail={"page_count": page_count, "max_pages": max_pages},
        )
    return page_count


def validate_pdf_bytes(data: bytes, *, max_pages: int | None = None) -> int:
    if PDF_HEADER not in data[:1024]:
        raise InvalidPdfError("File is not a PDF (missing %PDF- header).")
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted and not reader.decrypt(""):
            raise InvalidPdfError("PDF is encrypted and requires a password.")
        page_count = len(reader.pages)
    except InvalidPdfError:
        raise
    except Exception as exc:
        raise InvalidPdfError(f"Could not parse PDF: {exc}") from exc
    if page_count < 1:
        raise InvalidPdfError("PDF has no pages.")
    if max_pages is not None and page_count > max_pages:
        raise TooManyPagesError(
            f"PDF has {page_count} pages; the configured limit is {max_pages}.",
            detail={"page_count": page_count, "max_pages": max_pages},
        )
    return page_count


def _rotate_point(x: float, y: float, *, width: float, height: float, rotation: int) -> tuple[float, float]:
    """Rotate an unrotated top-left point into clockwise visual page space."""
    rotation = rotation % 360
    if rotation == 90:
        return (height - y, x)
    if rotation == 180:
        return (width - x, height - y)
    if rotation == 270:
        return (y, width - x)
    return (x, y)


def _annotation_rect_to_visual(
    rect: tuple[float, float, float, float],
    *,
    raw_width: float,
    raw_height: float,
    rotation: int,
    visual_width: float,
    visual_height: float,
) -> BBox:
    x0, y0, x1, y1 = rect
    # PDF user space is bottom-left; convert to unrotated top-left first.
    top = raw_height - y1
    bottom = raw_height - y0
    left, right = x0, x1
    corners = [
        _rotate_point(left, top, width=raw_width, height=raw_height, rotation=rotation),
        _rotate_point(right, top, width=raw_width, height=raw_height, rotation=rotation),
        _rotate_point(left, bottom, width=raw_width, height=raw_height, rotation=rotation),
        _rotate_point(right, bottom, width=raw_width, height=raw_height, rotation=rotation),
    ]
    xs = [point[0] for point in corners]
    ys = [point[1] for point in corners]
    return clamp_bbox(
        bbox(min(xs), min(ys), max(xs), max(ys)),
        visual_width,
        visual_height,
    )


def _resolve_annotation_link(
    reader: PdfReader,
    annotation: dict[str, object],
    page_index: int,
) -> tuple[str | None, int | None]:
    action = annotation.get("/A")
    if hasattr(action, "get_object"):
        action = action.get_object()  # type: ignore[union-attr]
    uri: str | None = None
    destination: object | None = annotation.get("/Dest")
    if isinstance(action, dict):
        action_dict = action
        action_type = str(action_dict.get("/S", ""))
        if action_type == "/URI":
            raw_uri = action_dict.get("/URI")
            if raw_uri is not None:
                uri = str(raw_uri)
        elif action_type == "/GoTo":
            destination = action_dict.get("/D")

    target_page: int | None = None
    if destination is not None:
        if hasattr(destination, "get_object"):
            destination = destination.get_object()  # type: ignore[union-attr]
        if isinstance(destination, str):
            named = reader.named_destinations.get(destination)
            if named is not None:
                destination = named
        page_ref: object | None = None
        if isinstance(destination, (list, tuple)) and destination:
            page_ref = destination[0]
        elif hasattr(destination, "page"):
            page_ref = destination.page  # type: ignore[union-attr]
        if page_ref is not None:
            try:
                target_page = reader.get_page_number(page_ref) + 1  # type: ignore[arg-type]
            except Exception:
                try:
                    target_page = reader.get_page_number(page_ref.get_object()) + 1  # type: ignore[union-attr]
                except Exception:
                    target_page = None
    _ = page_index
    return uri, target_page


def _read_pdf_extras(
    path: Path,
    *,
    visual_sizes: list[tuple[float, float]],
    raws: list[tuple[float, float]],
    rotations: list[int],
) -> tuple[dict[str, object], list[TocEntry], list[list[LinkAnnotation]]]:
    try:
        reader = PdfReader(str(path), strict=False)
    except Exception:
        return {}, [], [[] for _ in visual_sizes]

    metadata: dict[str, object] = {}
    if reader.metadata:
        for raw_key, raw_value in reader.metadata.items():
            key = str(raw_key).lstrip("/").lower().replace(" ", "_")
            metadata[key] = str(raw_value)

    toc: list[TocEntry] = []
    try:
        outline = reader.outline
    except Exception:
        outline = []

    def walk(items: list[object], level: int) -> None:
        for item in items:
            if isinstance(item, list):
                walk(item, level + 1)
                continue
            title = str(getattr(item, "title", "") or "").strip()
            page_number: int | None = None
            try:
                page_number = reader.get_destination_page_number(item) + 1  # type: ignore[arg-type]
            except Exception:
                page_number = None
            if title and page_number is not None:
                toc.append(TocEntry(title=title, page=page_number, level=max(1, level)))
        return

    if outline:
        try:
            walk(list(outline), 1)
        except Exception:
            toc = []

    links_by_page: list[list[LinkAnnotation]] = [[] for _ in visual_sizes]
    for page_index, pdf_page in enumerate(reader.pages):
        if page_index >= len(links_by_page):
            break
        visual_width, visual_height = visual_sizes[page_index]
        raw_width, raw_height = raws[page_index]
        rotation = rotations[page_index]
        annotations = pdf_page.get("/Annots")
        if annotations is None:
            continue
        try:
            annots = annotations.get_object() if hasattr(annotations, "get_object") else annotations
        except Exception:
            continue
        if not isinstance(annots, list):
            continue
        for annot_ref in annots:
            try:
                annot = annot_ref.get_object() if hasattr(annot_ref, "get_object") else annot_ref
                if not isinstance(annot, dict):
                    continue
                if str(annot.get("/Subtype")) != "/Link":
                    continue
                rect = annot.get("/Rect")
                if rect is None:
                    continue
                coords = tuple(float(value) for value in rect)
                if len(coords) != 4:
                    continue
                uri, target = _resolve_annotation_link(reader, annot, page_index)
                if not uri and target is None:
                    continue
                box = _annotation_rect_to_visual(
                    coords,  # type: ignore[arg-type]
                    raw_width=raw_width,
                    raw_height=raw_height,
                    rotation=rotation,
                    visual_width=visual_width,
                    visual_height=visual_height,
                )
                if box.area > 0:
                    links_by_page[page_index].append(
                        LinkAnnotation(bbox=box, uri=uri, target_page=target)
                    )
            except Exception:
                continue
    return metadata, toc, links_by_page


def ingest_pdf(
    path: str | Path,
    *,
    extract_tables: bool = True,
) -> IngestedDocument:
    """Read a PDF into words, tables, link annotations, metadata and outline."""
    pdf_path = Path(path)
    warnings: list[str] = []
    pages: list[PageData] = []

    try:
        pdf = pdfplumber.open(str(pdf_path))
    except Exception as exc:
        raise InvalidPdfError(f"Could not open PDF: {exc}") from exc

    try:
        for index, page in enumerate(pdf.pages, start=1):
            page_width = float(page.width)
            page_height = float(page.height)
            rotation = int(getattr(page, "rotation", 0) or 0) % 360
            words: list[Word] = []
            try:
                raw_words = page.extract_words(
                    keep_blank_chars=False,
                    use_text_flow=False,
                    x_tolerance=1.5,
                    y_tolerance=2.0,
                    extra_attrs=["size", "fontname"],
                )
            except Exception as exc:
                raw_words = []
                warnings.append(f"Page {index}: text extraction failed ({exc}).")
            for raw in raw_words:
                text = str(raw.get("text", "")).strip()
                if not text:
                    continue
                try:
                    size = float(raw.get("size") or 10.0)
                except (TypeError, ValueError):
                    size = 10.0
                words.append(
                    Word(
                        text=text,
                        x0=float(raw["x0"]),
                        y0=float(raw["top"]),
                        x1=float(raw["x1"]),
                        y1=float(raw["bottom"]),
                        size=size,
                        fontname=str(raw.get("fontname") or ""),
                        source="pdf",
                    )
                )

            tables: list[TableData] = []
            if extract_tables:
                try:
                    found = page.find_tables()
                except Exception as exc:
                    found = []
                    warnings.append(f"Page {index}: table detection failed ({exc}).")
                for table in found:
                    try:
                        rows_raw = table.extract()
                    except Exception:
                        continue
                    if not rows_raw:
                        continue
                    rows = [[("" if cell is None else str(cell)) for cell in row] for row in rows_raw]
                    # pdfplumber sometimes treats a column of aligned text as a
                    # grid. Require at least two populated columns and two rows.
                    cleaned = clean_table_rows(rows)
                    populated_cols = (
                        sum(1 for col in range(len(cleaned[0])) if any(row[col] for row in cleaned))
                        if cleaned
                        else 0
                    )
                    populated_rows = sum(1 for row in cleaned if sum(1 for cell in row if cell) >= 2)
                    if len(cleaned) < 2 or populated_cols < 2 or populated_rows < 2:
                        continue
                    html = table_to_html(cleaned)
                    if not html:
                        continue
                    x0, top, x1, bottom = (float(v) for v in table.bbox)
                    tables.append(
                        TableData(
                            bbox=clamp_bbox(bbox(x0, top, x1, bottom), page_width, page_height),
                            rows=cleaned,
                            html=html,
                            text=table_to_tsv(cleaned),
                        )
                    )

            pages.append(
                PageData(
                    number=index,
                    width=page_width,
                    height=page_height,
                    rotation=rotation,
                    words=words,
                    tables=tables,
                )
            )
    finally:
        pdf.close()

    raws: list[tuple[float, float]] = []
    try:
        reader = PdfReader(str(pdf_path), strict=False)
        for pdf_page in reader.pages:
            box_obj = pdf_page.cropbox if pdf_page.cropbox is not None else pdf_page.mediabox
            raw_width = float(abs(box_obj.width))
            raw_height = float(abs(box_obj.height))
            raws.append((raw_width, raw_height))
    except Exception:
        raws = [(page.width, page.height) for page in pages]
    while len(raws) < len(pages):
        raws.append((pages[len(raws)].width, pages[len(raws)].height))

    extras_metadata, toc, links_by_page = _read_pdf_extras(
        pdf_path,
        visual_sizes=[(page.width, page.height) for page in pages],
        raws=raws,
        rotations=[page.rotation for page in pages],
    )
    for page, links in zip(pages, links_by_page, strict=False):
        page.links = links

    metadata: dict[str, object] = {}
    if extras_metadata:
        metadata["pdf"] = extras_metadata
    return IngestedDocument(pages=pages, metadata=metadata, toc=toc, warnings=warnings)
