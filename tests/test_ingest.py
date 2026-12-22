from __future__ import annotations

from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from paperstruct.errors import InvalidPdfError, TooManyPagesError
from paperstruct.ingest import ingest_pdf, validate_pdf_bytes, validate_pdf_file


def test_ingest_test_pdf_words_with_real_spaces(fixtures: Path) -> None:
    doc = ingest_pdf(fixtures / "test.pdf")
    page = doc.pages[0]
    assert page.number == 1
    assert (page.width, page.height) == (612.0, 792.0)
    words = [word.text for word in page.words]
    assert words[0] == "Document"
    assert words[1] == "Big"
    assert "Some" in words and "text." in words
    assert doc.pages[0].tables == []  # no false-positive table from aligned text
    assert doc.metadata["pdf"]["producer"].startswith("Skia/PDF")


def test_ingest_table_pdf_builds_clean_html(fixtures: Path) -> None:
    doc = ingest_pdf(fixtures / "table.pdf")
    tables = doc.pages[0].tables
    assert len(tables) == 1
    table = tables[0]
    assert table.rows == [["Column 1", "Column 2"], ["Data 1A", "Data 1B"], ["Data 2A", "Data 2B"]]
    assert table.html == (
        "<table><thead><tr><th>Column 1</th><th>Column 2</th></tr></thead>"
        "<tbody><tr><td>Data 1A</td><td>Data 1B</td></tr>"
        "<tr><td>Data 2A</td><td>Data 2B</td></tr></tbody></table>"
    )
    assert "Column 1\tColumn 2" in table.text


def test_ingest_empty_and_mixed_pages(fixtures: Path) -> None:
    doc = ingest_pdf(fixtures / "some_empty_pages.pdf")
    assert len(doc.pages) == 5
    assert [len(page.words) for page in doc.pages] == [0, 2, 0, 2, 0]
    assert doc.pages[1].text == "First page"
    assert doc.pages[3].text == "Third page"


def test_ingest_rejects_invalid_and_too_large_pdfs(fixtures: Path) -> None:
    with pytest.raises(InvalidPdfError):
        validate_pdf_file(fixtures / "error.pdf")
    with pytest.raises(InvalidPdfError):
        validate_pdf_bytes(b"not a pdf")
    with pytest.raises(TooManyPagesError) as exc:
        validate_pdf_file(fixtures / "some_empty_pages.pdf", max_pages=2)
    assert exc.value.code == "too_many_pages"


def test_ingest_rejects_encrypted_pdf(tmp_path: Path) -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.encrypt("secret")
    path = tmp_path / "encrypted.pdf"
    with path.open("wb") as handle:
        writer.write(handle)
    with pytest.raises(InvalidPdfError, match="encrypted"):
        validate_pdf_file(path)


def test_ingest_links_and_outline(tmp_path: Path) -> None:
    path = tmp_path / "links.pdf"
    pdf = canvas.Canvas(str(path), pagesize=letter)
    pdf.setFont("Helvetica", 24)
    pdf.drawString(72, 720, "First Page Heading")
    pdf.bookmarkPage("p1")
    pdf.addOutlineEntry("First Page", "p1", level=0)
    pdf.setFont("Helvetica", 12)
    pdf.drawString(72, 680, "Visit Example")
    pdf.linkURL("https://example.com/path?q=1", (72, 676, 170, 696), relative=0)
    pdf.drawString(72, 650, "Jump to second page")
    pdf.linkRect("", "p2", (72, 646, 200, 666), relative=0)
    pdf.showPage()
    pdf.setFont("Helvetica", 24)
    pdf.drawString(72, 720, "Second Page Heading")
    pdf.bookmarkPage("p2")
    pdf.addOutlineEntry("Second Page", "p2", level=0)
    pdf.setFont("Helvetica", 12)
    pdf.drawString(72, 680, "Content on page two.")
    pdf.showPage()
    pdf.save()

    doc = ingest_pdf(path)
    assert [(entry.title, entry.page) for entry in doc.toc] == [("First Page", 1), ("Second Page", 2)]
    links = doc.pages[0].links
    assert len(links) == 2
    assert links[0].uri == "https://example.com/path?q=1"
    assert links[0].target_page is None
    assert 96 <= links[0].bbox.y0 <= 100
    assert links[1].uri is None
    assert links[1].target_page == 2
    assert doc.pages[1].links == []


def test_ingest_rotated_page_dimensions(tmp_path: Path) -> None:
    base = tmp_path / "base.pdf"
    pdf = canvas.Canvas(str(base), pagesize=(612, 792))
    pdf.setFont("Helvetica", 20)
    pdf.drawString(100, 700, "Rotated")
    pdf.showPage()
    pdf.save()
    reader = PdfReader(str(base))
    page = reader.pages[0]
    page.rotate(90)
    rotated = tmp_path / "rot.pdf"
    writer = PdfWriter()
    writer.add_page(page)
    with rotated.open("wb") as handle:
        writer.write(handle)

    doc = ingest_pdf(rotated)
    page_data = doc.pages[0]
    assert page_data.rotation == 90
    assert (page_data.width, page_data.height) == (792.0, 612.0)
    assert page_data.words  # text remains extractable in visual coordinates
    assert all(0 <= word.x0 <= page_data.width for word in page_data.words)


def test_ingest_does_not_crash_on_blank_pdf(fixtures: Path) -> None:
    doc = ingest_pdf(fixtures / "blank.pdf")
    assert len(doc.pages) == 1
    assert doc.pages[0].words == []
    assert doc.pages[0].tables == []
