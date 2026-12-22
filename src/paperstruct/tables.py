"""HTML and text rendering for extracted tables."""

from __future__ import annotations

import html
import re
from collections.abc import Sequence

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
