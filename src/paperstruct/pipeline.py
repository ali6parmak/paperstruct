"""End-to-end PDF analysis pipeline.

The stages are pure functions over data; this module only coordinates them:
ingest -> (OCR for scanned pages) -> layout -> postprocess -> formulas -> Document.
"""

from __future__ import annotations

import logging
import tempfile
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pypdfium2 as pdfium
from PIL import Image, ImageOps

from paperstruct import __version__
from paperstruct.config import Settings, get_settings
from paperstruct.errors import InvalidPdfError, ModelUnavailableError, OcrUnavailableError
from paperstruct.formulas import formula_available, recognize_formula
from paperstruct.ingest import PageData, ingest_pdf, validate_pdf_file
from paperstruct.layout import LayoutInput, get_backend
from paperstruct.ocr import ocr_words_from_result, recognize_image
from paperstruct.postprocess import BuiltPage, assign_heading_levels, build_page
from paperstruct.render import crop_bbox, render_page
from paperstruct.schema import (
    AnalysisInfo,
    AnalyzeOptions,
    Document,
    SegmentType,
    utc_now,
)
from paperstruct.table_models import (
    TABLE_MODEL_NAME,
    recognize_table,
    table_model_available,
)
from paperstruct.tables import table_html_to_text

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str, str], None]


def _emit(progress: ProgressCallback | None, percent: float, stage: str, message: str = "") -> None:
    if progress is not None:
        try:
            progress(max(0.0, min(100.0, percent)), stage, message)
        except Exception:  # progress reporting must never fail the analysis
            logger.debug("Progress callback failed", exc_info=True)


def _render_pages(pdf_doc: pdfium.PdfDocument, page_numbers: Sequence[int], dpi: int) -> list[Image.Image]:
    images: list[Image.Image] = []
    for page_number in page_numbers:
        page = pdf_doc[page_number - 1]
        try:
            bitmap = page.render(scale=dpi / 72.0)  # pyright: ignore[reportArgumentType]
            try:
                images.append(bitmap.to_pil().convert("RGB"))
            finally:
                bitmap.close()
        finally:
            page.close()
    return images


def _needs_ocr(page: PageData, mode: str) -> bool:
    if mode == "never":
        return False
    if mode == "always":
        return True
    text = page.text.strip()
    return len(page.words) < 3 or len(text) < 25


def _run_pipeline(
    pdf_path: Path,
    *,
    options: AnalyzeOptions,
    settings: Settings,
    document_id: str | None,
    filename: str | None,
    progress: ProgressCallback | None,
) -> Document:
    started = time.perf_counter()
    emit = lambda percent, stage, message="": _emit(progress, percent, stage, message)  # noqa: E731

    emit(1, "Validating", "Checking PDF structure and limits")
    page_count = validate_pdf_file(pdf_path, max_pages=settings.max_pages)

    emit(4, "Ingesting", f"Extracting text, tables and links from {page_count} page(s)")
    ingested = ingest_pdf(pdf_path, extract_tables=options.tables)
    warnings: list[str] = list(ingested.warnings)
    if len(ingested.pages) != page_count:
        page_count = len(ingested.pages)

    emit(10, "Loading", "Loading layout model" if options.layout != "heuristic" else "Starting offline layout")
    backend = get_backend(options.layout, settings)

    ocr_wanted = {page.number for page in ingested.pages if _needs_ocr(page, options.ocr)}
    formulas_enabled = options.formulas and formula_available()
    table_model_installed = options.tables and table_model_available()
    table_model_enabled = (
        options.tables
        and options.table_model != "never"
        and table_model_installed
    )
    base_dpi = settings.layout_dpi
    if formulas_enabled:
        base_dpi = max(base_dpi, 200)
    if ocr_wanted:
        base_dpi = max(base_dpi, settings.ocr_dpi, settings.layout_dpi)

    built_pages: list[BuiltPage] = []
    heading_sizes: dict[str, float] = {}
    ocr_pages: list[int] = []
    formula_disabled_warning_given = False
    table_model_used = False
    if options.tables and options.table_model == "always" and not table_model_installed:
        warnings.append(
            "Table structure model is not installed; using digital table extraction only. "
            "Run `uv sync --extra tables` to enable it."
        )
    batch_size = settings.page_batch_size
    done = 0

    pdf_doc = pdfium.PdfDocument(str(pdf_path))
    try:
        for batch_start in range(0, len(ingested.pages), batch_size):
            batch_pages = ingested.pages[batch_start : batch_start + batch_size]
            page_numbers = [page.number for page in batch_pages]
            images = _render_pages(pdf_doc, page_numbers, base_dpi)

            working_pages: list[PageData] = []
            inputs: list[LayoutInput] = []
            for page, image in zip(batch_pages, images, strict=True):
                working = page
                if page.number in ocr_wanted:
                    emit(
                        10 + 75 * done / max(page_count, 1),
                        "OCR",
                        f"Recognising text on page {page.number}",
                    )
                    try:
                        ocr_result = recognize_image(
                            image,
                            options.ocr_lang,
                            min_confidence=0.45,
                            threads=settings.onnx_threads or 4,
                            model_root_dir=settings.model_dir / "rapidocr",
                        )
                        ocr_words = ocr_words_from_result(
                            ocr_result,
                            page_width=page.width,
                            page_height=page.height,
                        )
                        digital_chars = len(page.text.strip())
                        ocr_chars = sum(len(word.text.strip()) for word in ocr_words)
                        use_ocr = (not page.words and bool(ocr_words)) or (
                            ocr_words and ocr_chars > max(25, int(digital_chars * 1.2))
                        )
                        if use_ocr:
                            working = page.with_words(ocr_words, ocr_used=True)
                            if page.number not in ocr_pages:
                                ocr_pages.append(page.number)
                    except OcrUnavailableError as exc:
                        warnings.append(f"Page {page.number}: OCR skipped ({exc.message}).")
                    except Exception as exc:  # OCR failure should not discard digital text
                        warnings.append(f"Page {page.number}: OCR failed ({exc}).")
                working_pages.append(working)
                inputs.append(LayoutInput(page=working, image=image))

            emit(
                10 + 75 * done / max(page_count, 1),
                "Layout",
                f"Detecting layout on pages {page_numbers[0]}–{page_numbers[-1]}",
            )
            try:
                boxes_batch = backend.detect_batch(inputs)
            except ModelUnavailableError:
                raise
            except Exception as exc:
                raise ModelUnavailableError(f"Layout analysis failed: {exc}") from exc

            for working, image, boxes in zip(working_pages, images, boxes_batch, strict=True):
                built = build_page(
                    working,
                    boxes,
                    source=backend.name,
                    warnings=warnings,
                    keep_empty_visual=True,
                )
                if formulas_enabled and not formula_disabled_warning_given:
                    for segment in built.page.segments:
                        if segment.type is not SegmentType.formula:
                            continue
                        pad_x = min(8.0, max(2.0, segment.bbox.width * 0.04))
                        pad_y = min(6.0, max(2.0, segment.bbox.height * 0.15))
                        padded = segment.bbox.model_copy(
                            update={
                                "x0": max(0.0, segment.bbox.x0 - pad_x),
                                "y0": max(0.0, segment.bbox.y0 - pad_y),
                                "x1": min(working.width, segment.bbox.x1 + pad_x),
                                "y1": min(working.height, segment.bbox.y1 + pad_y),
                            }
                        )
                        crop = crop_bbox(image, padded, working.width, working.height)
                        if crop.width < 6 or crop.height < 6:
                            continue
                        crop = ImageOps.expand(crop, border=10, fill="white")
                        try:
                            latex = recognize_formula(crop, settings)
                        except ModelUnavailableError as exc:
                            warnings.append(f"Formula recognition skipped: {exc.message}")
                            formula_disabled_warning_given = True
                            break
                        if latex:
                            segment.latex = latex
                if table_model_enabled:
                    table_image: Image.Image | None = None
                    table_image_owned = False
                    try:
                        for segment in built.page.segments:
                            if segment.type is not SegmentType.table:
                                continue
                            should_run = (
                                options.table_model == "always"
                                or working.ocr_used
                                or not (segment.html or "").strip()
                            )
                            if not should_run:
                                continue
                            if table_image is None:
                                if base_dpi >= 200:
                                    table_image = image
                                else:
                                    table_image = render_page(
                                        pdf_path,
                                        working.number,
                                        dpi=max(200, settings.ocr_dpi),
                                    )
                                    table_image_owned = True
                            crop = crop_bbox(
                                table_image, segment.bbox, working.width, working.height
                            )
                            if crop.width < 12 or crop.height < 12:
                                continue
                            try:
                                html = recognize_table(
                                    crop,
                                    settings,
                                    language=options.ocr_lang,
                                )
                            except ModelUnavailableError as exc:
                                warnings.append(
                                    f"Page {working.number}: table recognition skipped ({exc.message})."
                                )
                                table_model_enabled = False
                                break
                            if html:
                                segment.html = html
                                text = table_html_to_text(html)
                                if text:
                                    segment.text = text
                                segment.text_source = "ocr"
                                table_model_used = True
                                fallback_warning = (
                                    "A table region had no detected table grid; using its text as fallback."
                                )
                                if fallback_warning in warnings:
                                    warnings.remove(fallback_warning)
                    finally:
                        if table_image_owned and table_image is not None:
                            table_image.close()
                cleaned = [
                    segment
                    for segment in built.page.segments
                    if not (
                        segment.type in {SegmentType.formula, SegmentType.table}
                        and not segment.text.strip()
                        and not (segment.latex or "").strip()
                        and not (segment.html or "").strip()
                    )
                ]
                for order, segment in enumerate(cleaned):
                    segment.reading_order = order
                built.page.segments = cleaned
                built_pages.append(built)
                heading_sizes.update(built.heading_sizes)

                done += 1
                emit(
                    10 + 80 * done / max(page_count, 1),
                    "Postprocessing",
                    f"Structured page {working.number} of {page_count}",
                )
            for image in images:
                image.close()
    finally:
        pdf_doc.close()

    return _finalize_document(
        built_pages=built_pages,
        ingested_metadata=ingested.metadata,
        ingested_toc=ingested.toc,
        document_id=document_id,
        filename=filename or pdf_path.name,
        backend_name=backend.name,
        model_id=backend.model_id,
        device=backend.device,
        started=started,
        ocr_pages=ocr_pages,
        warnings=warnings,
        heading_sizes=heading_sizes,
        table_model=TABLE_MODEL_NAME if table_model_used else None,
        progress=progress,
    )


def _finalize_document(
    *,
    built_pages: list[BuiltPage],
    ingested_metadata: dict[str, object],
    ingested_toc: Sequence[Any],
    document_id: str | None,
    filename: str,
    backend_name: str,
    model_id: str | None,
    device: str,
    started: float,
    ocr_pages: list[int],
    warnings: list[str],
    heading_sizes: dict[str, float],
    table_model: str | None,
    progress: ProgressCallback | None,
) -> Document:
    from paperstruct.schema import Page, TocEntry

    typed_pages: list[Page] = [built.page for built in built_pages]
    unique_warnings = list(dict.fromkeys(warnings))
    metadata = dict(ingested_metadata)
    metadata.setdefault("producer", f"Paperstruct {__version__}")
    toc = [entry for entry in ingested_toc if isinstance(entry, TocEntry)]
    document = Document(
        id=document_id or uuid.uuid4().hex,
        filename=filename,
        metadata=metadata,
        toc=toc,
        pages=typed_pages,
        analysis=AnalysisInfo(
            backend=backend_name,
            model=model_id,
            device=device,
            duration_ms=int((time.perf_counter() - started) * 1000),
            ocr_pages=sorted(ocr_pages),
            table_model=table_model,
            warnings=unique_warnings,
        ),
        created_at=utc_now(),
        updated_at=utc_now(),
    )
    assign_heading_levels(document, heading_sizes)
    _emit(progress, 100, "Done", f"Analyzed {len(document.pages)} page(s)")
    return document


def analyze_pdf(
    source: str | Path | bytes,
    options: AnalyzeOptions | None = None,
    *,
    settings: Settings | None = None,
    document_id: str | None = None,
    filename: str | None = None,
    progress: ProgressCallback | None = None,
) -> Document:
    """Analyze a PDF path or bytes and return a canonical ``Document``."""
    active_settings = settings or get_settings()
    active_options = options or AnalyzeOptions()
    if isinstance(source, bytes):
        with tempfile.TemporaryDirectory(prefix="paperstruct-") as directory:
            path = Path(directory) / (filename or "document.pdf")
            path.write_bytes(source)
            return _run_pipeline(
                path,
                options=active_options,
                settings=active_settings,
                document_id=document_id,
                filename=filename or "document.pdf",
                progress=progress,
            )
    path = Path(source)
    if not path.exists():
        raise InvalidPdfError(f"PDF file not found: {path}")
    if not path.is_file():
        raise InvalidPdfError(f"Not a file: {path}")
    return _run_pipeline(
        path,
        options=active_options,
        settings=active_settings,
        document_id=document_id,
        filename=filename or path.name,
        progress=progress,
    )
