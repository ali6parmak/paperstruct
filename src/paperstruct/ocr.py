"""OCR via RapidOCR (ONNX, CPU/GPU) and searchable-PDF generation.

Language codes are mapped explicitly to PP-OCR recognition routes so callers
never pass Tesseract codes to an incompatible engine.
"""

from __future__ import annotations

import io
import logging
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from paperstruct.errors import OcrUnavailableError
from paperstruct.geometry import BBox, bbox
from paperstruct.ingest import Word
from paperstruct.schema import utc_now

logger = logging.getLogger(__name__)

# ISO 639-1/2 and friendly names -> PP-OCR recognition route.
_REC_ROUTES: dict[str, str] = {
    "auto": "ch",
    "ch": "ch",
    "zh": "ch",
    "zh-cn": "ch",
    "zh-hans": "ch",
    "chinese": "ch",
    "chinese_simplified": "ch",
    "en": "en",
    "eng": "en",
    "english": "en",
    "ko": "korean",
    "kor": "korean",
    "korean": "korean",
    "ja": "japan",
    "jp": "japan",
    "japanese": "japan",
    "ar": "arabic",
    "ara": "arabic",
    "arabic": "arabic",
    "ru": "cyrillic",
    "uk": "cyrillic",
    "be": "cyrillic",
    "bg": "cyrillic",
    "cyrillic": "cyrillic",
    "zh-tw": "chinese_cht",
    "zh-hant": "chinese_cht",
    "chinese_cht": "chinese_cht",
}
for _latin_code in ["fr", "fra", "french", "de", "deu", "ger", "german", "es", "spa", "spanish", "it", "ita", "italian", "pt", "por", "portuguese", "nl", "nld", "dutch", "sv", "swe", "swedish", "da", "dan", "danish", "no", "nor", "norwegian", "nb", "nn", "fi", "fin", "finnish", "pl", "pol", "polish", "cs", "ces", "czech", "sk", "slk", "slovak", "tr", "tur", "turkish", "ro", "ron", "romanian", "hu", "hun", "hungarian", "id", "ind", "indonesian", "ms", "msa", "malay", "vi", "vie", "vietnamese", "ca", "cat", "catalan", "gl", "glg", "galician", "eu", "eus", "basque", "la", "lat", "latin", "hr", "hrv", "croatian", "sl", "slv", "slovenian", "et", "est", "estonian", "lv", "lav", "latvian", "lt", "lit", "lithuanian"]:
    _REC_ROUTES[_latin_code] = "latin"

SUPPORTED_OCR_LANGUAGES: list[dict[str, str]] = [
    {"code": "auto", "name": "Auto (Chinese + English + Japanese)", "route": "ch"},
    {"code": "en", "name": "English", "route": "en"},
    {"code": "zh", "name": "Chinese (Simplified)", "route": "ch"},
    {"code": "zh-TW", "name": "Chinese (Traditional)", "route": "chinese_cht"},
    {"code": "ko", "name": "Korean", "route": "korean"},
    {"code": "ja", "name": "Japanese", "route": "japan"},
    {"code": "fr", "name": "French", "route": "latin"},
    {"code": "de", "name": "German", "route": "latin"},
    {"code": "es", "name": "Spanish", "route": "latin"},
    {"code": "it", "name": "Italian", "route": "latin"},
    {"code": "pt", "name": "Portuguese", "route": "latin"},
    {"code": "nl", "name": "Dutch", "route": "latin"},
    {"code": "ar", "name": "Arabic", "route": "arabic"},
    {"code": "ru", "name": "Russian", "route": "cyrillic"},
]


def resolve_ocr_language(language: str | None) -> tuple[str, str, bool]:
    """Return (canonical_input, rec_route, use_ppocr_v4)."""
    raw = (language or "auto").strip().lower()
    if raw not in _REC_ROUTES:
        supported = ", ".join(item["code"] for item in SUPPORTED_OCR_LANGUAGES)
        raise ValueError(f"Unsupported OCR language {language!r}. Supported: {supported}.")
    route = _REC_ROUTES[raw]
    return raw, route, route == "chinese_cht"


@dataclass(slots=True)
class OcrLine:
    text: str
    bbox: BBox
    confidence: float


@dataclass(slots=True)
class OcrImageResult:
    width: int
    height: int
    language: str
    route: str
    lines: list[OcrLine]
    duration_ms: int


@dataclass(slots=True)
class OcrPageResult:
    number: int
    width: float
    height: float
    lines: list[OcrLine]
    duration_ms: int


@dataclass(slots=True)
class OcrDocumentResult:
    language: str
    pages: list[OcrPageResult]
    duration_ms: int
    engine: str = "rapidocr"
    created_at: str = field(default_factory=lambda: utc_now().isoformat())

    def to_dict(self) -> dict[str, object]:
        return {
            "language": self.language,
            "engine": self.engine,
            "duration_ms": self.duration_ms,
            "created_at": self.created_at,
            "pages": [
                {
                    "number": page.number,
                    "width": page.width,
                    "height": page.height,
                    "duration_ms": page.duration_ms,
                    "lines": [
                        {
                            "text": line.text,
                            "bbox": line.bbox.model_dump(),
                            "confidence": round(line.confidence, 4),
                        }
                        for line in page.lines
                    ],
                }
                for page in self.pages
            ],
        }


@dataclass(slots=True)
class _EngineSlot:
    engine: Any
    lock: threading.Lock


_ENGINES: dict[str, _EngineSlot] = {}
_ENGINES_LOCK = threading.Lock()


def default_ocr_model_dir() -> Path:
    from paperstruct.config import get_settings

    return get_settings().model_dir / "rapidocr"


def build_ocr_params(
    rec_route: str,
    *,
    use_v4: bool,
    threads: int,
    model_root_dir: str | Path | None = None,
) -> dict[str, Any]:
    from rapidocr import EngineType, ModelType, OCRVersion

    version = OCRVersion.PPOCRV4 if use_v4 else OCRVersion.PPOCRV5
    det_lang = "multi"
    cls_lang = "multi" if not use_v4 else "ch"
    params: dict[str, Any] = {
        "Global.log_level": "error",
        "Global.text_score": 0.45,
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Det.lang_type": det_lang,
        "Det.model_type": ModelType.MOBILE,
        "Det.ocr_version": version,
        "Rec.engine_type": EngineType.ONNXRUNTIME,
        "Rec.lang_type": rec_route,
        "Rec.model_type": ModelType.MOBILE,
        "Rec.ocr_version": version,
        "Cls.engine_type": EngineType.ONNXRUNTIME,
        "Cls.lang_type": cls_lang,
        "Cls.model_type": ModelType.MOBILE,
        "Cls.ocr_version": version,
        "EngineConfig.onnxruntime.intra_op_num_threads": threads,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    }
    if model_root_dir is not None:
        params["Global.model_root_dir"] = str(model_root_dir)
    return params


def _get_engine(
    rec_route: str,
    *,
    use_v4: bool,
    threads: int = 4,
    model_root_dir: str | Path | None = None,
) -> _EngineSlot:
    root = Path(model_root_dir) if model_root_dir is not None else default_ocr_model_dir()
    key = f"{rec_route}:{'v4' if use_v4 else 'v5'}:{threads}:{root}"
    slot = _ENGINES.get(key)
    if slot is not None:
        return slot
    with _ENGINES_LOCK:
        slot = _ENGINES.get(key)
        if slot is None:
            try:
                from rapidocr import RapidOCR
            except Exception as exc:  # pragma: no cover - required dependency
                raise OcrUnavailableError(f"RapidOCR is not installed: {exc}") from exc
            try:
                engine = RapidOCR(
                    params=build_ocr_params(
                        rec_route,
                        use_v4=use_v4,
                        threads=threads,
                        model_root_dir=root,
                    )
                )
            except Exception as exc:
                raise OcrUnavailableError(f"Could not initialise OCR engine: {exc}") from exc
            slot = _EngineSlot(engine=engine, lock=threading.Lock())
            _ENGINES[key] = slot
        return slot


def recognize_image(
    image: Image.Image,
    language: str = "auto",
    *,
    min_confidence: float = 0.45,
    threads: int = 4,
    model_root_dir: str | Path | None = None,
) -> OcrImageResult:
    """Run OCR on a PIL image; returned boxes are in image pixels."""
    raw_language, rec_route, use_v4 = resolve_ocr_language(language)
    slot = _get_engine(
        rec_route,
        use_v4=use_v4,
        threads=threads,
        model_root_dir=model_root_dir,
    )
    started = time.perf_counter()
    with slot.lock:
        try:
            output = slot.engine(image.convert("RGB"))
        except Exception as exc:
            raise OcrUnavailableError(f"OCR inference failed: {exc}") from exc
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    lines: list[OcrLine] = []
    boxes = getattr(output, "boxes", None)
    texts = getattr(output, "txts", None)
    scores = getattr(output, "scores", None)
    if boxes is not None and texts is not None:
        for index, raw_text in enumerate(texts):
            text = str(raw_text).strip()
            if not text:
                continue
            score = float(scores[index]) if scores is not None and index < len(scores) else 0.0
            if score < min_confidence:
                continue
            points = np.asarray(boxes[index], dtype=float)
            x0 = float(points[:, 0].min())
            y0 = float(points[:, 1].min())
            x1 = float(points[:, 0].max())
            y1 = float(points[:, 1].max())
            if x1 - x0 < 1 or y1 - y0 < 1:
                continue
            lines.append(
                OcrLine(
                    text=text,
                    bbox=bbox(x0, y0, x1, y1),
                    confidence=max(0.0, min(1.0, score)),
                )
            )
    return OcrImageResult(
        width=image.width,
        height=image.height,
        language=raw_language,
        route=rec_route,
        lines=lines,
        duration_ms=elapsed_ms,
    )


def ocr_words_from_result(
    result: OcrImageResult,
    *,
    page_width: float,
    page_height: float,
) -> list[Word]:
    """Convert pixel-space OCR lines into page-point ``Word`` objects."""
    sx = page_width / max(result.width, 1)
    sy = page_height / max(result.height, 1)
    words: list[Word] = []
    for line in result.lines:
        x0, y0, x1, y1 = line.bbox.as_tuple()
        width_pt = (x1 - x0) * sx
        height_pt = (y1 - y0) * sy
        words.append(
            Word(
                text=line.text,
                x0=x0 * sx,
                y0=y0 * sy,
                x1=x1 * sx,
                y1=y1 * sy,
                size=max(4.0, min(width_pt, height_pt * 0.85)),
                fontname="ocr",
                source="ocr",
                confidence=line.confidence,
            )
        )
    return words


def ocr_page_result_from_image(
    result: OcrImageResult,
    *,
    page_number: int,
    page_width: float,
    page_height: float,
) -> OcrPageResult:
    sx = page_width / max(result.width, 1)
    sy = page_height / max(result.height, 1)
    lines = [
        OcrLine(
            text=line.text,
            bbox=bbox(
                line.bbox.x0 * sx,
                line.bbox.y0 * sy,
                line.bbox.x1 * sx,
                line.bbox.y1 * sy,
            ),
            confidence=line.confidence,
        )
        for line in result.lines
    ]
    return OcrPageResult(
        number=page_number,
        width=page_width,
        height=page_height,
        lines=lines,
        duration_ms=result.duration_ms,
    )


def words_to_ocr_lines(words: list[Word]) -> list[OcrLine]:
    return [
        OcrLine(text=word.text, bbox=word.bbox, confidence=word.confidence or 0.0)
        for word in words
    ]


def run_ocr_pdf(
    pdf_path: str | Path,
    language: str = "en",
    *,
    dpi: int = 200,
    threads: int = 4,
    model_root_dir: str | Path | None = None,
    progress: Callable[[float, str, str], None] | None = None,
) -> OcrDocumentResult:
    """OCR every page of a PDF into a document result in page points."""
    import pdfplumber

    from paperstruct.render import page_count, render_page

    # Validate language before rendering anything.
    resolve_ocr_language(language)
    total_pages = page_count(pdf_path)
    with pdfplumber.open(str(pdf_path)) as pdf:
        sizes = [(float(page.width), float(page.height)) for page in pdf.pages]
    started = time.perf_counter()
    pages: list[OcrPageResult] = []
    for index in range(1, total_pages + 1):
        if progress is not None:
            with suppress(Exception):
                progress(5 + 85 * (index - 1) / max(1, total_pages), "OCR", f"Recognising page {index} of {total_pages}")
        image = render_page(pdf_path, index, dpi=dpi)
        image_result = recognize_image(
            image,
            language,
            threads=threads,
            model_root_dir=model_root_dir,
        )
        width, height = sizes[index - 1]
        pages.append(
            ocr_page_result_from_image(
                image_result,
                page_number=index,
                page_width=width,
                page_height=height,
            )
        )
    if progress is not None:
        with suppress(Exception):
            progress(95, "OCR", "OCR complete")
    return OcrDocumentResult(
        language=language,
        pages=pages,
        duration_ms=int((time.perf_counter() - started) * 1000),
    )


# ---------------------------------------------------------------------------
# Searchable PDF output

_CID_FONTS: dict[str, str] = {
    "latin": "Helvetica",
    "simplified": "STSong-Light",
    "traditional": "MSung-Light",
    "japanese": "HeiseiMin-W3",
    "korean": "HYSMyeongJo-Medium",
}
_FONT_LOCK = threading.Lock()
_REGISTERED_CID_FONTS: set[str] = set()


def _has_range(text: str, ranges: list[tuple[int, int]]) -> bool:
    for char in text:
        code = ord(char)
        for start, end in ranges:
            if start <= code <= end:
                return True
    return False


def _pick_font_name(text: str, language: str) -> str:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont

    if _has_range(text, [(0xAC00, 0xD7AF), (0x1100, 0x11FF)]):
        kind = "korean"
    elif _has_range(text, [(0x3040, 0x30FF)]) or (language.lower() in {"ja", "japan", "japanese"} and _has_range(text, [(0x4E00, 0x9FFF)])):
        kind = "japanese"
    elif _has_range(text, [(0x4E00, 0x9FFF), (0x3400, 0x4DBF)]):
        kind = "traditional" if language.lower() in {"zh-tw", "zh-hant", "chinese_cht"} else "simplified"
    else:
        kind = "latin"
    font_name = _CID_FONTS[kind]
    if kind == "latin":
        return font_name
    with _FONT_LOCK:
        if font_name not in _REGISTERED_CID_FONTS:
            pdfmetrics.registerFont(UnicodeCIDFont(font_name))
            _REGISTERED_CID_FONTS.add(font_name)
    return font_name


def _draw_hidden_lines(canvas: Any, lines: list[OcrLine], page_width: float, page_height: float, language: str) -> None:
    from reportlab.pdfbase import pdfmetrics

    for line in lines:
        text = line.text.strip()
        if not text:
            continue
        box = line.bbox
        if box.width <= 0.5 or box.height <= 0.5:
            continue
        font_name = _pick_font_name(text, language)
        font_size = max(3.5, min(box.height * 0.72, 28.0))
        text_width = pdfmetrics.stringWidth(text, font_name, font_size)
        horizontal_scale = 100.0
        if text_width > box.width and text_width > 0:
            horizontal_scale = max(12.0, 100.0 * box.width / text_width)
        text_object = canvas.beginText()
        text_object.setTextRenderMode(3)  # invisible, still searchable
        text_object.setFont(font_name, font_size)
        text_object.setHorizScale(horizontal_scale)
        baseline = page_height - box.y1 + max(0.05 * box.height, 0.4)
        text_object.setTextOrigin(box.x0, baseline)
        text_object.textOut(text)
        canvas.drawText(text_object)


def build_searchable_pdf(
    source_pdf: str | Path,
    document: OcrDocumentResult,
    output_path: str | Path,
    *,
    render_page_fn: Any | None = None,
) -> Path:
    """Overlay invisible OCR text on the original PDF pages.

    Unrotated pages keep their original vector content and receive a merged
    invisible text layer. Rotated pages are rasterised at 150 DPI and rebuilt
    in visual orientation so the hidden layer aligns with what is displayed.
    """
    from pypdf import PdfReader, PdfWriter
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    source = Path(source_pdf)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    reader = PdfReader(str(source))
    writer = PdfWriter()
    pages_by_number = {page.number: page for page in document.pages}

    for index, pdf_page in enumerate(reader.pages, start=1):
        ocr_page = pages_by_number.get(index)
        rotation = int(pdf_page.rotation or 0) % 360
        if ocr_page is None or not ocr_page.lines:
            writer.add_page(pdf_page)
            continue
        if rotation == 0:
            page_width = float(pdf_page.mediabox.width)
            page_height = float(pdf_page.mediabox.height)
        else:
            page_width = ocr_page.width
            page_height = ocr_page.height

        overlay_buffer = io.BytesIO()
        pdf_canvas = canvas.Canvas(overlay_buffer, pagesize=(page_width, page_height))
        if rotation != 0:
            from paperstruct.render import render_page

            image = render_page(source, index, dpi=150)
            pdf_canvas.drawImage(ImageReader(image), 0, 0, width=page_width, height=page_height)
        _draw_hidden_lines(pdf_canvas, ocr_page.lines, page_width, page_height, document.language)
        pdf_canvas.showPage()
        pdf_canvas.save()
        overlay_page = PdfReader(io.BytesIO(overlay_buffer.getvalue())).pages[0]
        if rotation != 0:
            writer.add_page(overlay_page)
        else:
            writer.add_page(pdf_page)
            writer.pages[-1].merge_page(overlay_page)
    _ = render_page_fn
    with target.open("wb") as handle:
        writer.write(handle)
    return target


def clear_engine_cache() -> None:
    with _ENGINES_LOCK:
        _ENGINES.clear()
