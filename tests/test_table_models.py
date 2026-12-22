from __future__ import annotations

from paperstruct.table_models import normalize_table_prediction
from paperstruct.tables import table_html_to_text


def test_table_html_to_text_flattens_cells() -> None:
    html = (
        "<table><thead><tr><th>City</th><th>Country</th></tr></thead>"
        "<tbody><tr><td>Paris</td><td>France</td></tr></tbody></table>"
    )
    assert table_html_to_text(html) == "City\tCountry\nParis\tFrance"
    assert table_html_to_text("") == ""


def test_normalize_table_prediction_promotes_first_row_and_drops_empty_rows() -> None:
    raw = (
        "<html><body><table>"
        "<tr><td colspan='2'></td></tr>"
        "<tr><td>Column 1</td><td>Column 2</td></tr>"
        "<tr><td>Data 1A</td><td>Data 1B</td></tr>"
        "<tr><td></td><td></td></tr>"
        "</table></body></html>"
    )
    normalized = normalize_table_prediction(raw)
    assert normalized.startswith("<table><thead><tr><th>Column 1</th><th>Column 2</th></tr></thead>")
    assert "<tbody><tr><td>Data 1A</td><td>Data 1B</td></tr></tbody>" in normalized
    assert "colspan='2'" not in normalized and 'colspan="2"' not in normalized
    assert table_html_to_text(normalized) == "Column 1\tColumn 2\nData 1A\tData 1B"


def test_normalize_table_prediction_preserves_spans_and_sanitizes() -> None:
    raw = (
        "<table><tr><td colspan='2' onclick='evil()'>Header</td></tr>"
        "<tr><td rowspan='2'>A</td><td>B</td></tr>"
        "<tr><td>C</td></tr><script>alert(1)</script></table>"
    )
    normalized = normalize_table_prediction(raw)
    assert '<th colspan="2">Header</th>' in normalized
    assert '<td rowspan="2">A</td>' in normalized
    assert "onclick" not in normalized and "script" not in normalized.lower()


def test_normalize_table_prediction_rejects_empty() -> None:
    assert normalize_table_prediction("") == ""
    assert normalize_table_prediction("<html><body></body></html>") == ""
    assert normalize_table_prediction("<table><tr><td></td></tr></table>") == ""
