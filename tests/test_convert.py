from __future__ import annotations

import io
import zipfile
from pathlib import Path

from paperstruct.convert import (
    convert_document,
    convert_pdf,
    render_html,
    render_markdown,
    sanitize_table_html,
    sanitize_url,
    slugify,
)
from paperstruct.schema import (
    BBox,
    ConvertFormat,
    ConvertOptions,
    Document,
    Link,
    Page,
    Segment,
    SegmentType,
    TocEntry,
)


def sample_document() -> Document:
    segments1 = [
        Segment(
            id="p1-s0",
            page=1,
            type=SegmentType.title,
            bbox=BBox(x0=10, y0=10, x1=300, y1=40),
            text="A <Title> & More",
            reading_order=0,
            level=1,
        ),
        Segment(
            id="p1-s1",
            page=1,
            type=SegmentType.text,
            bbox=BBox(x0=10, y0=50, x1=300, y1=80),
            text="See Example site and page 2.",
            reading_order=1,
            links=[
                Link(start=4, end=11, uri="https://example.com/a(b)"),
                Link(start=21, end=27, target_page=2),
            ],
        ),
        Segment(
            id="p1-s2",
            page=1,
            type=SegmentType.list_item,
            bbox=BBox(x0=10, y0=90, x1=200, y1=110),
            text="First item",
            reading_order=2,
        ),
        Segment(
            id="p1-s3",
            page=1,
            type=SegmentType.list_item,
            bbox=BBox(x0=10, y0=112, x1=200, y1=132),
            text="Second item",
            reading_order=3,
        ),
        Segment(
            id="p1-s4",
            page=1,
            type=SegmentType.table,
            bbox=BBox(x0=10, y0=140, x1=300, y1=200),
            text="A\tB\n1\t2",
            html="<table><tr><td onclick='x'>A</td><td>B</td></tr></table><script>alert(1)</script>",
            reading_order=4,
        ),
        Segment(
            id="p1-s5",
            page=1,
            type=SegmentType.formula,
            bbox=BBox(x0=10, y0=210, x1=150, y1=240),
            text="x^2",
            latex="x^2 + y^2 = z^2",
            reading_order=5,
        ),
        Segment(
            id="p1-s6",
            page=1,
            type=SegmentType.page_footer,
            bbox=BBox(x0=10, y0=760, x1=300, y1=780),
            text="Footer noise",
            reading_order=6,
        ),
        Segment(
            id="p1-s7",
            page=1,
            type=SegmentType.picture,
            bbox=BBox(x0=300, y0=300, x1=500, y1=400),
            reading_order=7,
        ),
    ]
    segments2 = [
        Segment(
            id="p2-s0",
            page=2,
            type=SegmentType.section_header,
            bbox=BBox(x0=10, y0=10, x1=300, y1=40),
            text="Second Section",
            reading_order=0,
            level=2,
        ),
        Segment(
            id="p2-s1",
            page=2,
            type=SegmentType.list_item,
            bbox=BBox(x0=10, y0=50, x1=200, y1=70),
            text="Other item",
            reading_order=1,
        ),
    ]
    return Document(
        id="doc-test",
        filename="My Paper.pdf",
        metadata={"pdf": {"title": "Ignored Meta"}},
        toc=[],
        pages=[
            Page(number=1, width=600, height=800, segments=segments1),
            Page(number=2, width=600, height=800, segments=segments2),
        ],
    )


def test_slugify_and_sanitize_helpers() -> None:
    used: set[str] = set()
    assert slugify("Hello, World!", used) == "hello-world"
    assert slugify("Hello, World!", used) == "hello-world-2"
    assert sanitize_url("javascript:alert(1)") is None
    assert sanitize_url("https://example.com") == "https://example.com"
    assert sanitize_url("mailto:a@b.com") == "mailto:a@b.com"
    cleaned = sanitize_table_html(
        "<table><tr><td colspan='2' onclick='x'>A</td></tr><script>alert(1)</script></table>"
    )
    assert cleaned == '<table><tr><td colspan="2">A</td></tr></table>'


def test_markdown_conversion_structure_links_toc_and_assets() -> None:
    doc = sample_document()
    options = ConvertOptions(format=ConvertFormat.markdown, toc=True, embed_images=False)
    result = convert_document(doc, options)
    text = result.content if isinstance(result.content, str) else result.content.decode()
    assert result.filename == "My-Paper.md"
    assert result.media_type.startswith("text/markdown")
    assert "## Contents" in text
    assert "[A \\<Title\\> & More](#a-title-more)" in text
    assert '<a id="a-title-more"></a>\n\n# A \\<Title\\> & More' in text
    assert "See [Example](https://example.com/a%28b%29) site and [page 2](#page-2)." in text
    assert "- First item\n- Second item" in text
    assert '<tr><td>A</td><td>B</td></tr>' in text
    assert "alert(1)" not in text
    assert "$$\nx^2 + y^2 = z^2\n$$" in text
    assert "Footer noise" not in text
    assert '*[Figure on page 1]*' in text
    assert '<a id="page-2"></a>' in text
    assert "## Second Section" in text
    assert "\n---\n" in text
    assert result.assets == {}


def test_markdown_embeds_picture_when_pdf_available(fixtures: Path) -> None:
    doc = Document(
        filename="pic.pdf",
        pages=[
            Page(
                number=1,
                width=612,
                height=792,
                segments=[
                    Segment(
                        id="p1-s0",
                        page=1,
                        type=SegmentType.picture,
                        bbox=BBox(x0=100, y0=100, x1=400, y1=300),
                        reading_order=0,
                    )
                ],
            )
        ],
    )
    embedded = convert_document(doc, ConvertOptions(format="markdown", embed_images=True), pdf_path=fixtures / "image.pdf")
    assert "data:image/png;base64," in str(embedded.content)
    linked = convert_document(doc, ConvertOptions(format="markdown", embed_images=False), pdf_path=fixtures / "image.pdf")
    assert "_pictures/figure-p1-1.png" in str(linked.content)
    assert "_pictures/figure-p1-1.png" in linked.assets
    assert linked.assets["_pictures/figure-p1-1.png"].startswith(b"\x89PNG")


def test_html_conversion_escapes_and_sanitizes() -> None:
    doc = sample_document()
    result = convert_document(doc, ConvertOptions(format="html", toc=True, embed_images=False))
    html = str(result.content)
    assert html.startswith("<!doctype html>")
    assert "<title>A &lt;Title&gt; &amp; More</title>" in html
    assert 'id="a-title-more"' in html
    assert '<a href="https://example.com/a(b)">Example</a>' in html
    assert '<a href="#page-2">page 2</a>' in html
    assert 'onclick' not in html and "alert(1)" not in html
    assert 'class="formula"' in html and "\\[x^2 + y^2 = z^2\\]" in html
    assert "Footer noise" not in html
    assert '<section class="page" id="page-2">' in html


def test_html_toc_from_pdf_outline_links_page_anchors() -> None:
    doc = Document(
        filename="outline.pdf",
        toc=[TocEntry(title="Intro", page=1, level=1), TocEntry(title="Next", page=2, level=1)],
        pages=[
            Page(number=1, width=100, height=100, segments=[]),
            Page(number=2, width=100, height=100, segments=[]),
        ],
    )
    html, _ = render_html(doc, options=ConvertOptions(format="html", toc=True))
    assert 'href="#page-1"' in html and 'href="#page-2"' in html
    markdown, _ = render_markdown(doc, options=ConvertOptions(format="markdown", toc=True))
    assert "- [Intro](#page-1)" in markdown
    assert '<a id="page-1"></a>' in markdown


def test_zip_bundle_contains_all_formats_and_assets(fixtures: Path) -> None:
    doc = sample_document()
    result = convert_document(
        doc,
        ConvertOptions(format="zip", toc=True, embed_images=False),
        pdf_path=fixtures / "image.pdf",
    )
    assert result.media_type == "application/zip"
    assert result.filename == "My-Paper.zip"
    with zipfile.ZipFile(io.BytesIO(result.content_bytes)) as archive:
        names = set(archive.namelist())
    assert {"My-Paper.md", "My-Paper.html", "My-Paper.json", "_pictures/figure-p1-1.png"} <= names


def test_json_conversion_is_canonical_document() -> None:
    doc = sample_document()
    result = convert_document(doc, ConvertOptions(format="json"))
    assert result.media_type == "application/json"
    assert '"schema_version": "1.0"' in str(result.content)
    assert '"footer noise"' not in str(result.content).lower() or "Footer noise" in str(result.content)


def test_convert_pdf_end_to_end_heuristic(fixtures: Path, settings: object) -> None:
    from paperstruct.schema import AnalyzeOptions

    result = convert_pdf(
        fixtures / "test.pdf",
        ConvertOptions(format="markdown"),
        analyze_options=AnalyzeOptions(layout="heuristic", ocr="never", formulas=False),
        settings=settings,  # type: ignore[arg-type]
    )
    assert str(result.content).startswith("#") or "# " in str(result.content)
    assert "Document Big Centered Title" in str(result.content)
    assert "Some text. Lorem Ipsum" in str(result.content)
