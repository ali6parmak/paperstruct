#!/usr/bin/env python3
"""Evaluate Paperstruct's layout/reading-order/conversion quality on golden fixtures.

Usage:
    uv run python benchmarks/evaluate.py --layout pp-doclayout-v4 --json benchmarks/results/latest.json
    uv run python benchmarks/evaluate.py --layout heuristic
"""

from __future__ import annotations

import argparse
import json
import re
import resource
import statistics
import sys
import time
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from paperstruct import __version__  # noqa: E402
from paperstruct.config import Settings  # noqa: E402
from paperstruct.convert import convert_document  # noqa: E402
from paperstruct.geometry import BBox, iou  # noqa: E402
from paperstruct.ingest import ingest_pdf  # noqa: E402
from paperstruct.pipeline import analyze_pdf  # noqa: E402
from paperstruct.schema import AnalyzeOptions, ConvertOptions, Document, SegmentType  # noqa: E402

_WS_RE = re.compile(r"\s+")


def norm(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().casefold()


def alnum_count(text: str) -> int:
    return sum(1 for char in text if char.isalnum())


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self._row = []
        elif tag in {"td", "th"} and self._row is not None:
            self._cell = []
        elif tag == "br" and self._cell is not None:
            self._cell.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"td", "th"} and self._cell is not None and self._row is not None:
            self._row.append(_WS_RE.sub(" ", "".join(self._cell)).strip())
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if any(self._row):
                self.rows.append(self._row)
            self._row = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


def parse_table(html: str | None) -> list[list[str]]:
    if not html:
        return []
    parser = _TableParser()
    try:
        parser.feed(html)
        parser.close()
    except Exception:
        return []
    return parser.rows


def table_cell_f1(expected_tables: list[list[list[str]]], segments: list[Any]) -> tuple[float, int]:
    produced = [parse_table(seg.html) for seg in segments if seg.type is SegmentType.table and seg.html]
    expected_counts: Counter[str] = Counter()
    produced_counts: Counter[str] = Counter()
    for table in expected_tables:
        for row in table:
            for cell in row:
                if cell:
                    expected_counts[norm(cell)] += 1
    for table in produced:
        for row in table:
            for cell in row:
                if cell:
                    produced_counts[norm(cell)] += 1
    if not expected_counts:
        return 1.0, 0
    overlap = sum(min(count, produced_counts[cell]) for cell, count in expected_counts.items())
    precision = overlap / max(1, sum(produced_counts.values()))
    recall = overlap / sum(expected_counts.values())
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return f1, len(produced)


def evaluate_case(
    case: dict[str, Any],
    *,
    layout: str,
    base_settings: Settings,
    no_ocr: bool,
    table_model: str | None = None,
) -> dict[str, Any]:
    pdf_path = ROOT / case["pdf"]
    options_data = dict(case.get("analysis", {}))
    options_data["layout"] = layout
    if no_ocr:
        options_data["ocr"] = "never"
    if table_model is not None:
        options_data["table_model"] = table_model
    options = AnalyzeOptions(**options_data)
    runs = int(case.get("_runs", 1))
    durations: list[float] = []
    document: Document | None = None
    for _ in range(runs):
        started = time.perf_counter()
        document = analyze_pdf(pdf_path, options, settings=base_settings)
        durations.append((time.perf_counter() - started) * 1000)
    assert document is not None
    duration_ms = statistics.median(durations)

    failures: list[str] = []
    segments = [segment for page in document.pages for segment in page.segments]
    present_types = {segment.type.value for segment in segments}
    for required in case.get("required_types", []):
        if required not in present_types:
            failures.append(f"missing required type {required}")
    for forbidden in case.get("forbidden_types", []):
        if forbidden in present_types:
            failures.append(f"unexpected type {forbidden}")
    if "title_contains" in case:
        title = document.title or ""
        if norm(case["title_contains"]) not in norm(title):
            failures.append(f"title {title!r} missing {case['title_contains']!r}")
    if "max_segments" in case and len(segments) > int(case["max_segments"]):
        failures.append(f"got {len(segments)} segments, expected <= {case['max_segments']}")
    if "nonempty_pages" in case:
        actual = [page.number for page in document.pages if page.segments]
        if actual != case["nonempty_pages"]:
            failures.append(f"nonempty pages {actual} != {case['nonempty_pages']}")

    # Region recall (type + IoU>=0.5 + text substring).
    golden_regions = case.get("regions", [])
    matched_regions = 0
    for region in golden_regions:
        page_number = int(region.get("page", 1))
        if page_number < 1 or page_number > len(document.pages):
            failures.append(f"golden region page {page_number} missing")
            continue
        box = BBox(
            x0=region["bbox"][0],
            y0=region["bbox"][1],
            x1=region["bbox"][2],
            y1=region["bbox"][3],
        )
        region_type = SegmentType(region["type"])
        needle = norm(region.get("text_contains", ""))
        match = None
        for segment in document.pages[page_number - 1].segments:
            if segment.type is not region_type:
                continue
            if iou(segment.bbox, box) < 0.5:
                continue
            if needle and needle not in norm(segment.text):
                continue
            match = segment
            break
        if match is not None:
            matched_regions += 1
        else:
            failures.append(f"region {region['type']} p{page_number} {region.get('text_contains', '')!r} missed")
    region_recall = matched_regions / len(golden_regions) if golden_regions else 1.0

    # Reading-order term matching (greedy in-order search over page/reading order).
    ordered_text = norm(" ".join(segment.text for segment in segments))
    order_terms = case.get("order_terms", [])
    cursor = 0
    order_matched = 0
    for term in order_terms:
        index = ordered_text.find(norm(term), cursor)
        if index >= 0:
            order_matched += 1
            cursor = index + len(norm(term))
    reading_order_accuracy = order_matched / len(order_terms) if order_terms else 1.0
    if order_terms and order_matched < len(order_terms):
        failures.append(f"reading order terms matched {order_matched}/{len(order_terms)}")

    # Digital-text retention (skipped when OCR produced text).
    ocr_used = bool(document.analysis and document.analysis.ocr_pages)
    retention: float | None
    if ocr_used or case.get("requires_ocr"):
        retention = None
    else:
        ingested = ingest_pdf(pdf_path, extract_tables=False)
        source_chars = alnum_count(" ".join(word.text for page in ingested.pages for word in page.words))
        output_chars = alnum_count(" ".join(segment.text for segment in segments))
        retention = output_chars / source_chars if source_chars else 1.0
        if retention < 0.98:
            failures.append(f"text retention {retention:.3f} < 0.98")

    # Table accuracy.
    table_f1: float | None = None
    if "expected_tables" in case:
        table_f1, produced_tables = table_cell_f1(case["expected_tables"], segments)
        if table_f1 < 1.0:
            failures.append(f"table cell F1 {table_f1:.2f} (tables={produced_tables})")

    # Formula LaTeX check.
    latex_count = sum(1 for segment in segments if segment.type is SegmentType.formula and segment.latex)
    formula_available = False
    if case.get("requires_latex"):
        from paperstruct.formulas import formula_available as fa

        formula_available = fa()
        if formula_available and latex_count == 0:
            failures.append("formula LaTeX expected but none recognised")
        elif not formula_available:
            failures.append("formula extra not installed (latex skipped)")

    # Markdown checks.
    markdown = ""
    try:
        markdown = str(
            convert_document(document, ConvertOptions(format="markdown", toc=False), pdf_path=pdf_path).content
        )
    except Exception as exc:
        failures.append(f"markdown conversion failed: {exc}")
    md_checks = 0
    md_passed = 0
    for needle in case.get("markdown_must_contain", []):
        md_checks += 1
        if needle in markdown:
            md_passed += 1
        else:
            failures.append(f"markdown missing {needle!r}")
    for needle in case.get("markdown_must_not_contain", []):
        md_checks += 1
        if needle not in markdown:
            md_passed += 1
        else:
            failures.append(f"markdown unexpectedly contains {needle!r}")
    if formula_available and latex_count:
        for needle in case.get("markdown_must_contain_if_latex", []):
            md_checks += 1
            if needle in markdown:
                md_passed += 1
            else:
                failures.append(f"markdown missing {needle!r}")

    return {
        "id": case["id"],
        "pdf": case["pdf"],
        "pages": document.page_count,
        "segments": len(segments),
        "duration_ms": round(duration_ms, 1),
        "ms_per_page": round(duration_ms / max(1, document.page_count), 1),
        "retention": round(retention, 4) if retention is not None else None,
        "reading_order_accuracy": round(reading_order_accuracy, 4),
        "region_recall": round(region_recall, 4),
        "regions_matched": matched_regions,
        "regions_total": len(golden_regions),
        "table_cell_f1": round(table_f1, 4) if table_f1 is not None else None,
        "latex_segments": latex_count,
        "markdown_checks": f"{md_passed}/{md_checks}",
        "checks_passed": not failures,
        "failures": failures,
        "warnings": document.analysis.warnings if document.analysis else [],
        "ocr_pages": document.analysis.ocr_pages if document.analysis else [],
        "table_model": document.analysis.table_model if document.analysis else None,
        "backend": document.analysis.backend if document.analysis else None,
        "device": document.analysis.device if document.analysis else None,
        "model": document.analysis.model if document.analysis else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=["pp-doclayout-v4", "heuristic"], default="pp-doclayout-v4")
    parser.add_argument("--runs", type=int, default=1, help="Median over N runs per case.")
    parser.add_argument("--json", type=Path, default=None, help="Write full results JSON here.")
    parser.add_argument("--golden", type=Path, default=ROOT / "benchmarks/golden/cases.json")
    parser.add_argument("--no-ocr", action="store_true", help="Force OCR mode off for all cases.")
    parser.add_argument(
        "--table-model",
        choices=["auto", "always", "never"],
        default=None,
        help="Override table structure model mode for all cases.",
    )
    parser.add_argument("--only", action="append", default=None, help="Case id(s) to run.")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any case fails.")
    args = parser.parse_args()

    golden = json.loads(args.golden.read_text(encoding="utf-8"))
    cases = golden["cases"]
    if args.only:
        wanted = set(args.only)
        cases = [case for case in cases if case["id"] in wanted]

    base_settings = Settings()
    results: list[dict[str, Any]] = []
    total_started = time.perf_counter()
    for case in cases:
        case_data = dict(case)
        case_data["_runs"] = max(1, args.runs)
        try:
            result = evaluate_case(
                case_data,
                layout=args.layout,
                base_settings=base_settings,
                no_ocr=args.no_ocr,
                table_model=args.table_model,
            )
        except Exception as exc:
            result = {
                "id": case["id"],
                "pdf": case["pdf"],
                "checks_passed": False,
                "failures": [f"exception: {type(exc).__name__}: {exc}"],
                "duration_ms": None,
                "pages": 0,
                "segments": 0,
            }
        results.append(result)
        status = "PASS" if result.get("checks_passed") else "FAIL"
        print(
            f"{status:4} {result['id']:22} pages={result.get('pages', '-'):<2} "
            f"ms={result.get('duration_ms', '-')!s:<7} retain={result.get('retention')} "
            f"order={result.get('reading_order_accuracy', '-')} regions={result.get('regions_matched', '-')}/"
            f"{result.get('regions_total', '-')} md={result.get('markdown_checks', '-')}"
        )
        for failure in result.get("failures", []):
            print(f"     - {failure}")
    wall_ms = (time.perf_counter() - total_started) * 1000

    successful = [result for result in results if isinstance(result.get("duration_ms"), (int, float))]
    pages_total = sum(int(result.get("pages", 0)) for result in successful)
    retention_values = [result["retention"] for result in successful if result.get("retention") is not None]
    order_values = [result["reading_order_accuracy"] for result in successful if result.get("reading_order_accuracy") is not None]
    region_entries = [result for result in successful if result.get("regions_total")]
    region_recall = (
        sum(result["regions_matched"] for result in region_entries)
        / max(1, sum(result["regions_total"] for result in region_entries))
    )
    md_passed = md_total = 0
    for result in successful:
        if "/" in str(result.get("markdown_checks", "")):
            passed, total = str(result["markdown_checks"]).split("/", 1)
            md_passed += int(passed)
            md_total += int(total)
    model_info = next(
        ({"backend": r["backend"], "model": r["model"], "device": r["device"]} for r in successful if r.get("backend")),
        {},
    )
    summary: dict[str, Any] = {
        "paperstruct_version": __version__,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "layout": args.layout,
        "runs_per_case": args.runs,
        "cases": len(results),
        "cases_passed": sum(1 for result in results if result.get("checks_passed")),
        "pages": pages_total,
        "wall_ms": round(wall_ms, 1),
        "model_ms_per_page": round(
            sum(float(result["duration_ms"]) for result in successful) / max(1, pages_total), 1
        ),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "mean_text_retention": round(sum(retention_values) / len(retention_values), 4) if retention_values else None,
        "mean_reading_order_accuracy": round(sum(order_values) / len(order_values), 4) if order_values else None,
        "golden_region_recall": round(region_recall, 4) if region_entries else None,
        "markdown_checks": f"{md_passed}/{md_total}",
        **model_info,
        "results": results,
    }
    print("\nSummary")
    print(json.dumps({key: value for key, value in summary.items() if key != "results"}, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Wrote {args.json}")
    if args.strict and summary["cases_passed"] != summary["cases"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
