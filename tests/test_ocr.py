from __future__ import annotations

from pathlib import Path

import pytest

from paperstruct.config import Settings
from paperstruct.ocr import (
    SUPPORTED_OCR_LANGUAGES,
    build_searchable_pdf,
    ocr_page_result_from_image,
    recognize_image,
    resolve_ocr_language,
)
from paperstruct.render import page_count, render_page


def test_ocr_language_routes_are_explicit() -> None:
    assert resolve_ocr_language("auto") == ("auto", "ch", False)
    assert resolve_ocr_language("en") == ("en", "en", False)
    assert resolve_ocr_language("FR") == ("fr", "latin", False)
    assert resolve_ocr_language("Korean") == ("korean", "korean", False)
    assert resolve_ocr_language("ja") == ("ja", "japan", False)
    assert resolve_ocr_language("ru") == ("ru", "cyrillic", False)
    assert resolve_ocr_language("zh-TW") == ("zh-tw", "chinese_cht", True)
    assert resolve_ocr_language(None) == ("auto", "ch", False)
    assert {entry["code"] for entry in SUPPORTED_OCR_LANGUAGES} >= {"auto", "en", "fr", "ko", "ja", "ar"}
    with pytest.raises(ValueError, match="Unsupported OCR language"):
        resolve_ocr_language("klingon")


@pytest.mark.slow
@pytest.mark.integration
def test_ocr_english_scan(fixtures: Path) -> None:
    image = render_page(fixtures / "ocr-sample-english.pdf", 1, dpi=200)
    result = recognize_image(image, "en", threads=2)
    text = " ".join(line.text for line in result.lines)
    assert "Test text OCR" in text
    assert all(line.confidence >= 0.45 for line in result.lines)
    assert all(0 <= line.bbox.x0 < result.width for line in result.lines)


@pytest.mark.slow
@pytest.mark.integration
def test_ocr_french_scan(fixtures: Path) -> None:
    image = render_page(fixtures / "ocr-sample-french.pdf", 1, dpi=200)
    result = recognize_image(image, "fr", threads=2)
    text = " ".join(line.text for line in result.lines)
    assert "procurer" in text


@pytest.mark.slow
@pytest.mark.integration
def test_searchable_pdf_contains_recognised_text(fixtures: Path, tmp_path: Path) -> None:
    import pdfplumber

    source = fixtures / "ocr-sample-english.pdf"
    image = render_page(source, 1, dpi=200)
    result = recognize_image(image, "en", threads=2)
    with pdfplumber.open(source) as pdf:
        width, height = pdf.pages[0].width, pdf.pages[0].height
    ocr_page = ocr_page_result_from_image(result, page_number=1, page_width=width, page_height=height)
    from paperstruct.ocr import OcrDocumentResult

    document = OcrDocumentResult(language="en", pages=[ocr_page], duration_ms=result.duration_ms)
    output = tmp_path / "searchable.pdf"
    build_searchable_pdf(source, document, output)
    assert page_count(output) == 1
    with pdfplumber.open(output) as pdf:
        text = pdf.pages[0].extract_text() or ""
    assert "Test text OCR" in text.replace("\n", " ")


@pytest.mark.slow
@pytest.mark.integration
def test_ocr_pipeline_on_scanned_pdf(fixtures: Path, settings: Settings) -> None:
    from paperstruct.pipeline import analyze_pdf
    from paperstruct.schema import AnalyzeOptions

    doc = analyze_pdf(
        fixtures / "ocr-sample-english.pdf",
        AnalyzeOptions(ocr="auto", formulas=False),
        settings=settings,
    )
    assert doc.pages[0].ocr_used is True
    assert doc.analysis is not None and 1 in doc.analysis.ocr_pages
    assert any("Test text OCR" in s.text for s in doc.pages[0].segments)
