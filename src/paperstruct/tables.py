"""HTML and text rendering for extracted tables."""

from __future__ import annotations

import html
import re
from collections.abc import Sequence
from html.parser import HTMLParser

_WS_RE = re.compile(r"\s+")


def _clean_cell(cell: object) -> str:
    if cell is None:
        return ""
    return _WS_RE.sub(" ", str(cell)).strip()


def clean_table_rows(rows: Sequence[Sequence[object]]) -> list[list[str]]:
    """Normalise a raw pdfplumber table and drop fully empty border rows/columns."""
    grid = [[_clean_cell(cell) for cell in row] for row in rows if row is not None]
    if not grid:
        return []
    width = max(len(row) for row in grid)
    grid = [row + [""] * (width - len(row)) for row in grid]
    while grid and not any(grid[0]):
        grid.pop(0)
    while grid and not any(grid[-1]):
        grid.pop()
    if not grid:
        return []
    while grid and all(row[0] == "" for row in grid):
        for row in grid:
            row.pop(0)
    while grid and all(row[-1] == "" for row in grid):
        for row in grid:
            row.pop()
    return grid


def table_to_tsv(rows: Sequence[Sequence[object]]) -> str:
    return "\n".join("\t".join(_clean_cell(cell) for cell in row) for row in rows)


def table_to_html(rows: Sequence[Sequence[object]]) -> str:
    """Render a table grid as a clean HTML table with the first row as header."""
    grid = clean_table_rows(rows)
    if not grid:
        return ""
    parts: list[str] = ["<table>"]
    header = grid[0]
    body = grid[1:]
    if body and any(header):
        parts.append("<thead><tr>")
        parts.extend(f"<th>{html.escape(cell)}</th>" for cell in header)
        parts.append("</tr></thead>")
    else:
        body = grid
    if body:
        parts.append("<tbody>")
        for row in body:
            parts.append("<tr>")
            parts.extend(f"<td>{html.escape(cell)}</td>" for cell in row)
            parts.append("</tr>")
        parts.append("</tbody>")
    parts.append("</table>")
    return "".join(parts)


def table_from_html_cells(cells: Sequence[Sequence[str]]) -> str:
    """Small helper for tests and for rebuilding simple HTML tables."""
    return table_to_html(cells)


class _TableTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "tr":
            self._flush_row()
            self._row = []
        elif tag in {"td", "th"}:
            if self._row is None:
                self._row = []
            self._cell = []
        elif tag == "br" and self._cell is not None:
            self._cell.append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"td", "th"}:
            if self._row is not None and self._cell is not None:
                self._row.append(_clean_cell("".join(self._cell)))
            self._cell = None
        elif tag == "tr":
            self._flush_row()

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)

    def _flush_row(self) -> None:
        if self._row:
            self.rows.append(self._row)
        self._row = None
        self._cell = None


def table_html_to_text(raw: str | None) -> str:
    """Extract clean TSV-like text from an HTML table for search and retrieval."""
    if not raw:
        return ""
    parser = _TableTextParser()
    try:
        parser.feed(raw)
        parser.close()
        parser._flush_row()
    except Exception:
        return ""
    return "\n".join("\t".join(row) for row in parser.rows if any(cell for cell in row))
