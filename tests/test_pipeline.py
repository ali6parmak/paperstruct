from __future__ import annotations

from pathlib import Path

import pytest

from paperstruct.config import Settings
from paperstruct.errors import InvalidPdfError
from paperstruct.pipeline import analyze_pdf
from paperstruct.schema import AnalyzeOptions, Document, SegmentType


def test_heuristic_pipeline_on_digital_document(fixtures: Path, settings: Settings) -> None:
    options = AnalyzeOptions(layout="heuristic", ocr="never", formulas=False)
    progress: list[tuple[float, str]] = []
    doc = analyze_pdf(
        fixtures / "test.pdf",
        options,
        settings=settings,
        progress=lambda percent, stage, message: progress.append((percent, stage)),
    )
    assert doc.filename == "test.pdf"
    assert doc.page_count == 1
    assert doc.analysis is not None and doc.analysis.backend == "heuristic"
    assert doc.analysis.duration_ms >= 0
    assert progress and progress[-1][0] == 100
    segments = doc.pages[0].segments
    assert segments[0].type is SegmentType.title
    assert segments[0].text == "Document Big Centered Title"
    assert any(segment.type is SegmentType.list_item and segment.text == "FORMULA" for segment in segments)
    assert not any(segment.type is SegmentType.table for segment in segments)
    assert "Some text." in " ".join(segment.text for segment in segments)


def test_heuristic_pipeline_on_table_pdf_preserves_html(fixtures: Path, settings: Settings) -> None:
    options = AnalyzeOptions(layout="heuristic", ocr="never", formulas=False)
    doc = analyze_pdf(fixtures / "table.pdf", options, settings=settings)
    segments = doc.pages[0].segments
    assert len(segments) == 1
    assert segments[0].type is SegmentType.table
    assert segments[0].html is not None and "<th>Column 1</th>" in segments[0].html


def test_heuristic_analysis_is_deterministic(fixtures: Path, settings: Settings) -> None:
    options = AnalyzeOptions(layout="heuristic", ocr="never", formulas=False)
    first = analyze_pdf(fixtures / "toc-test.pdf", options, settings=settings)
    second = analyze_pdf(fixtures / "toc-test.pdf", options, settings=settings)
    signature = lambda doc: [  # noqa: E731
        (s.type, s.text, s.bbox, s.reading_order) for p in doc.pages for s in p.segments
    ]
    assert signature(first) == signature(second)
    assert first.id != second.id


def test_pipeline_blank_and_empty_pages(fixtures: Path, settings: Settings) -> None:
    options = AnalyzeOptions(layout="heuristic", ocr="never", formulas=False)
    blank = analyze_pdf(fixtures / "blank.pdf", options, settings=settings)
    assert blank.page_count == 1 and blank.pages[0].segments == []
    sparse = analyze_pdf(fixtures / "some_empty_pages.pdf", options, settings=settings)
    assert sparse.page_count == 5
    assert [p.number for p in sparse.pages if p.segments] == [2, 4]


def test_pipeline_rejects_bad_pdf(fixtures: Path, settings: Settings) -> None:
    with pytest.raises(InvalidPdfError):
        analyze_pdf(fixtures / "error.pdf", settings=settings)
    with pytest.raises(InvalidPdfError):
        analyze_pdf(fixtures / "does-not-exist.pdf", settings=settings)


def test_analyze_accepts_bytes(fixtures: Path, settings: Settings) -> None:
    data = (fixtures / "table.pdf").read_bytes()
    options = AnalyzeOptions(layout="heuristic", ocr="never", formulas=False)
    doc = analyze_pdf(data, options, settings=settings, filename="memory.pdf")
    assert doc.filename == "memory.pdf"
    assert doc.pages[0].segments[0].type is SegmentType.table


@pytest.mark.slow
@pytest.mark.integration
def test_neural_pipeline_on_real_pdf(fixtures: Path, settings: Settings) -> None:
    doc = analyze_pdf(fixtures / "test.pdf", AnalyzeOptions(ocr="never"), settings=settings)
    assert doc.analysis is not None
    assert doc.analysis.backend == "pp-doclayout-v4"
    assert doc.analysis.model and "PP-DocLayoutV4" in doc.analysis.model
    assert doc.title == "Document Big Centered Title"
    segments = doc.pages[0].segments
    assert segments[0].type is SegmentType.title
    assert any("Some text. Lorem Ipsum" in s.text for s in segments)
    # Every text-bearing segment should have text or visual content.
    for segment in segments:
        if segment.type is SegmentType.picture:
            continue
        assert segment.text.strip() or segment.html or segment.latex


@pytest.mark.slow
@pytest.mark.integration
def test_neural_table_pdf(fixtures: Path, settings: Settings) -> None:
    doc = analyze_pdf(fixtures / "table.pdf", AnalyzeOptions(ocr="never", formulas=False), settings=settings)
    tables = [s for s in doc.pages[0].segments if s.type is SegmentType.table]
    assert tables and tables[0].html and "<th>Column 1</th>" in tables[0].html


def test_table_model_auto_skips_good_digital_tables(
    monkeypatch: pytest.MonkeyPatch, fixtures: Path, settings: Settings
) -> None:
    calls: list[str] = []

    def fail_if_called(image, settings, **kwargs):  # type: ignore[no-untyped-def]
        calls.append("called")
        return "<table><tr><td>model</td></tr></table>"

    monkeypatch.setattr("paperstruct.pipeline.table_model_available", lambda: True)
    monkeypatch.setattr("paperstruct.pipeline.recognize_table", fail_if_called)
    options = AnalyzeOptions(
        layout="heuristic", ocr="never", tables=True, table_model="auto", formulas=False
    )
    doc = analyze_pdf(fixtures / "table.pdf", options, settings=settings)
    assert calls == []
    assert doc.analysis is not None and doc.analysis.table_model is None
    table = next(s for s in doc.pages[0].segments if s.type is SegmentType.table)
    assert "<th>Column 1</th>" in (table.html or "")
    assert table.text_source == "pdf"


def test_table_model_always_replaces_html_when_available(
    monkeypatch: pytest.MonkeyPatch, fixtures: Path, settings: Settings
) -> None:
    calls: list[object] = []

    def fake_recognize(image, settings, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(image)
        return (
            "<table><thead><tr><th>Model Col 1</th><th>Model Col 2</th></tr></thead>"
            "<tbody><tr><td>Model A</td><td>Model B</td></tr></tbody></table>"
        )

    monkeypatch.setattr("paperstruct.pipeline.table_model_available", lambda: True)
    monkeypatch.setattr("paperstruct.pipeline.recognize_table", fake_recognize)
    options = AnalyzeOptions(
        layout="heuristic", ocr="never", tables=True, table_model="always", formulas=False
    )
    doc = analyze_pdf(fixtures / "table.pdf", options, settings=settings)
    assert len(calls) == 1
    assert doc.analysis is not None and doc.analysis.table_model == "slanet-plus"
    table = next(s for s in doc.pages[0].segments if s.type is SegmentType.table)
    assert "Model Col 1" in (table.html or "")
    assert table.text == "Model Col 1\tModel Col 2\nModel A\tModel B"
    assert table.text_source == "ocr"


def test_table_model_missing_degrades_to_digital_tables(
    monkeypatch: pytest.MonkeyPatch, fixtures: Path, settings: Settings
) -> None:
    monkeypatch.setattr("paperstruct.pipeline.table_model_available", lambda: False)
    options = AnalyzeOptions(
        layout="heuristic", ocr="never", tables=True, table_model="always", formulas=False
    )
    doc = analyze_pdf(fixtures / "table.pdf", options, settings=settings)
    assert doc.analysis is not None and doc.analysis.table_model is None
    assert any("Table structure model is not installed" in warning for warning in doc.analysis.warnings)
    table = next(s for s in doc.pages[0].segments if s.type is SegmentType.table)
    assert "<th>Column 1</th>" in (table.html or "")


@pytest.mark.slow
@pytest.mark.integration
def test_real_table_model_on_scanned_table_page(fixtures: Path, tmp_path: Path) -> None:
    from platformdirs import user_cache_dir

    from paperstruct.render import render_page
    from paperstruct.table_models import table_model_available

    if not table_model_available():
        pytest.skip("optional table extra is not installed")
    image = render_page(fixtures / "table.pdf", 1, dpi=200)
    scan_path = tmp_path / "scanned-table.pdf"
    image.save(scan_path, "PDF", resolution=200.0)
    image.close()
    settings = Settings(
        data_dir=tmp_path / "data",
        cache_dir=Path(user_cache_dir("paperstruct", "paperstruct")),
        page_batch_size=2,
        ollama_url="http://127.0.0.1:9",
    )
    options = AnalyzeOptions(
        layout="pp-doclayout-v4",
        ocr="auto",
        ocr_lang="en",
        tables=True,
        table_model="auto",
        formulas=False,
    )
    doc = analyze_pdf(scan_path, options, settings=settings)
    assert doc.analysis is not None and doc.analysis.table_model == "slanet-plus"
    assert doc.analysis.ocr_pages == [1]
    table = next(s for s in doc.pages[0].segments if s.type is SegmentType.table)
    assert table.html is not None and "<thead>" in table.html
    assert "Column 1" in table.html and "Data 2B" in table.html
    assert not any("no detected table grid" in warning for warning in doc.analysis.warnings)


@pytest.mark.slow
@pytest.mark.integration
def test_real_table_model_on_table_fixture(fixtures: Path, tmp_path: Path) -> None:
    from platformdirs import user_cache_dir

    from paperstruct.table_models import table_model_available

    if not table_model_available():
        pytest.skip("optional table extra is not installed")
    settings = Settings(
        data_dir=tmp_path / "data",
        cache_dir=Path(user_cache_dir("paperstruct", "paperstruct")),
        page_batch_size=2,
        ollama_url="http://127.0.0.1:9",
    )
    options = AnalyzeOptions(
        layout="heuristic", ocr="never", tables=True, table_model="always", formulas=False
    )
    doc = analyze_pdf(fixtures / "table.pdf", options, settings=settings)
    assert doc.analysis is not None and doc.analysis.table_model == "slanet-plus"
    table = next(s for s in doc.pages[0].segments if s.type is SegmentType.table)
    assert table.html is not None and "<thead>" in table.html
    assert "<th>Column 1</th>" in table.html and "<th>Column 2</th>" in table.html
    assert "Data 1A" in table.html and "Data 2B" in table.html
    assert table.text == "Column 1\tColumn 2\nData 1A\tData 1B\nData 2A\tData 2B"
    from paperstruct.convert import convert_document
    from paperstruct.schema import ConvertOptions

    markdown = str(convert_document(doc, ConvertOptions(format="markdown")).content)
    html = str(convert_document(doc, ConvertOptions(format="html")).content)
    for output in (markdown, html):
        assert "<thead>" in output and "<th>Column 1</th>" in output
        assert "<td>Data 2B</td>" in output


def test_document_model_can_be_manually_edited_after_analysis(fixtures: Path, settings: Settings) -> None:
    options = AnalyzeOptions(layout="heuristic", ocr="never", formulas=False)
    doc = analyze_pdf(fixtures / "table.pdf", options, settings=settings)
    payload = doc.model_dump(mode="json")
    segment = payload["pages"][0]["segments"][0]
    segment["text"] = "Edited table text"
    edited = Document.model_validate(payload)
    assert edited.pages[0].segments[0].text == "Edited table text"
    # Pages and segments still round-trip through JSON.
    assert Document.model_validate_json(edited.model_dump_json()).pages[0].segments[0].text == "Edited table text"
