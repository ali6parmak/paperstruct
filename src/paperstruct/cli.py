"""Paperstruct command line interface (Typer + Rich)."""

from __future__ import annotations

import json
import logging
import os
import sys
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from rich.table import Table

from paperstruct import __version__
from paperstruct.config import get_settings
from paperstruct.convert import ConversionResult, convert_document
from paperstruct.errors import AppError
from paperstruct.formulas import ensure_formula_models, formula_available
from paperstruct.model_store import ensure_layout_model, layout_model_info, list_models
from paperstruct.ocr import (
    SUPPORTED_OCR_LANGUAGES,
    build_searchable_pdf,
    resolve_ocr_language,
    run_ocr_pdf,
)
from paperstruct.pipeline import analyze_pdf
from paperstruct.render import page_count
from paperstruct.schema import (
    AnalyzeOptions,
    ConvertFormat,
    ConvertOptions,
    Document,
    SegmentType,
)
from paperstruct.table_models import ensure_table_model, table_model_available

app = typer.Typer(
    name="paperstruct",
    help="Turn any PDF into structured, readable content.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)
models_app = typer.Typer(help="List, inspect and download models.", no_args_is_help=True)
app.add_typer(models_app, name="models")

stdout = Console()
stderr = Console(stderr=True)


def _fail(message: str, code: int = 1, *, detail: Any = None) -> None:
    stderr.print(f"[bold red]Error:[/bold red] {message}")
    if detail:
        stderr.print(str(detail), style="dim")
    raise typer.Exit(code=code)


def _option_error(exc: ValidationError) -> None:
    first = exc.errors()[0] if exc.errors() else {}
    location = ".".join(str(part) for part in first.get("loc", []))
    message = first.get("msg", str(exc))
    _fail(f"Invalid option {location}: {message}" if location else message, code=2)


def _parse_analyze_options(
    *,
    layout: str,
    ocr: str,
    ocr_lang: str,
    tables: bool,
    table_model: str,
    formulas: bool,
) -> AnalyzeOptions:
    try:
        return AnalyzeOptions.model_validate(
            {
                "layout": layout,
                "ocr": ocr,
                "ocr_lang": ocr_lang,
                "tables": tables,
                "table_model": table_model,
                "formulas": formulas,
            }
        )
    except ValidationError as exc:
        _option_error(exc)
        raise AssertionError("unreachable") from None


def _interactive() -> bool:
    return bool(sys.stderr.isatty())


@contextmanager
def _progress(enabled: bool) -> Iterator[Any]:
    if not enabled:
        yield lambda percent, stage, message="": None
        return
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=24),
        TextColumn("{task.percentage:>3.0f}%"),
        console=stderr,
        transient=True,
    ) as progress:
        task = progress.add_task("Starting…", total=100)

        def update(percent: float, stage: str, message: str = "") -> None:
            description = f"{stage}: {message}" if message else stage
            progress.update(task, completed=max(0.0, min(100.0, percent)), description=description[:88])

        yield update


def _status_payload(doc: Document) -> dict[str, Any]:
    return {
        "id": doc.id,
        "filename": doc.filename,
        "title": doc.title,
        "page_count": doc.page_count,
        "segments": sum(len(page.segments) for page in doc.pages),
        "backend": doc.analysis.backend if doc.analysis else None,
        "model": doc.analysis.model if doc.analysis else None,
        "device": doc.analysis.device if doc.analysis else None,
        "duration_ms": doc.analysis.duration_ms if doc.analysis else None,
        "warnings": doc.analysis.warnings if doc.analysis else [],
    }


def _print_document_summary(doc: Document) -> None:
    counts: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    for page in doc.pages:
        for segment in page.segments:
            counts[segment.type.value] += 1
            sources[segment.text_source] += 1
    stdout.print()
    stdout.print(Panel.fit(f"[bold]{doc.title or Path(doc.filename).stem or 'Untitled'}[/bold]\n[dim]{doc.filename}[/dim]", border_style="bright_black"))
    analysis = doc.analysis
    info_line = f"[bold]{doc.page_count}[/bold] page(s) · [bold]{sum(counts.values())}[/bold] segments"
    if analysis:
        info_line += f" · [dim]{analysis.backend} · {analysis.device or 'cpu'} · {analysis.duration_ms} ms[/dim]"
    stdout.print(info_line)
    if counts:
        table = Table(show_header=True, header_style="bold", box=None, padding=(0, 2))
        table.add_column("Segment type")
        table.add_column("Count", justify="right")
        for segment_type, count in counts.most_common():
            table.add_row(segment_type, str(count))
        stdout.print(table)
    if sources.get("ocr"):
        stdout.print(f"[dim]OCR text used on {sources['ocr']} segment(s).[/dim]")
    if analysis and analysis.warnings:
        stdout.print(Panel("\n".join(analysis.warnings), title="Warnings", border_style="yellow"))


def _write_document_json(doc: Document, output: Path | None) -> None:
    text = doc.model_dump_json(indent=2) + "\n"
    if output is None or str(output) == "-":
        sys.stdout.write(text)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# Commands


@app.callback()
def _root() -> None:
    """Paperstruct CLI."""


@app.command("version")
def version_command() -> None:
    """Print the installed version."""
    stdout.print(f"paperstruct {__version__}")


@app.command("analyze")
def analyze_command(
    pdf: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True, help="Input PDF file."),
    output: Path | None = typer.Option(None, "-o", "--output", help="Write canonical JSON document to this path ('-' for stdout)."),
    layout: str = typer.Option("pp-doclayout-v4", "--layout", help="Layout backend: pp-doclayout-v4 or heuristic."),
    ocr: str = typer.Option("auto", "--ocr", help="OCR mode: auto, always or never."),
    ocr_lang: str = typer.Option("auto", "--ocr-lang", help="OCR language code (auto, en, zh, ko, ja, fr, de, es, ...)."),
    tables: bool = typer.Option(True, "--tables/--no-tables", help="Extract tables."),
    table_model: str = typer.Option(
        "auto",
        "--table-model",
        help="Table structure model: auto (fallback), always or never (requires table extra).",
    ),
    formulas: bool = typer.Option(True, "--formulas/--no-formulas", help="Recognise formulas (requires formula extra)."),
    json_output: bool = typer.Option(False, "--json", help="Print the full canonical document JSON to stdout."),
) -> None:
    """Analyse a PDF and print or save its structured document."""
    options = _parse_analyze_options(
        layout=layout,
        ocr=ocr,
        ocr_lang=ocr_lang,
        tables=tables,
        table_model=table_model,
        formulas=formulas,
    )
    to_stdout_json = json_output or (output is not None and str(output) == "-")
    use_progress = not to_stdout_json and _interactive()
    try:
        with _progress(use_progress) as update:
            doc = analyze_pdf(pdf, options, progress=update)
        if output is not None and str(output) != "-":
            _write_document_json(doc, output)
        if json_output or (output is not None and str(output) == "-"):
            _write_document_json(doc, None)
        if not to_stdout_json:
            _print_document_summary(doc)
            if output is not None:
                stderr.print(f"[green]Wrote[/green] {output}")
    except AppError as exc:
        _fail(exc.message, detail=exc.detail)
    except OSError as exc:
        _fail(str(exc))


@app.command("convert")
def convert_command(
    source: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True, help="Input PDF or canonical JSON document."),
    format: str = typer.Option("markdown", "-f", "--format", help="Output format: markdown (md), html, json or zip."),
    output: Path | None = typer.Option(None, "-o", "--output", help="Output file or directory ('-' for stdout; omit to print text formats)."),
    toc: bool = typer.Option(False, "--toc/--no-toc", help="Include a generated table of contents."),
    embed_images: bool = typer.Option(False, "--embed-images/--no-embed-images", help="Embed image segments as data URIs instead of writing _pictures/."),
    layout: str = typer.Option("pp-doclayout-v4", "--layout", help="Layout backend when analysing a PDF."),
    ocr: str = typer.Option("auto", "--ocr", help="OCR mode when analysing a PDF."),
    ocr_lang: str = typer.Option("auto", "--ocr-lang", help="OCR language code when analysing a PDF."),
    tables: bool = typer.Option(True, "--tables/--no-tables", help="Extract tables when analysing a PDF."),
    table_model: str = typer.Option(
        "auto",
        "--table-model",
        help="Table structure model when analysing a PDF: auto, always or never.",
    ),
    formulas: bool = typer.Option(True, "--formulas/--no-formulas", help="Recognise formulas when analysing a PDF."),
    pdf: Path | None = typer.Option(None, "--pdf", exists=True, dir_okay=False, help="Original PDF for image crops when SOURCE is JSON."),
) -> None:
    """Convert a PDF or stored canonical JSON to Markdown, HTML, JSON or zip."""
    try:
        fmt_enum = ConvertFormat(str(format).strip().lower())
    except ValueError:
        _fail(f"Unsupported format {format!r}. Choose markdown, html, json or zip.", code=2)
        raise AssertionError("unreachable") from None
    to_stdout = output is None or str(output) == "-"
    effective_embed = embed_images or (
        to_stdout and fmt_enum in {ConvertFormat.markdown, ConvertFormat.html}
    )
    try:
        convert_options = ConvertOptions(format=fmt_enum, toc=toc, embed_images=effective_embed)
    except ValidationError as exc:
        _option_error(exc)
        raise AssertionError("unreachable") from None

    try:
        if source.suffix.lower() == ".json":
            try:
                document = Document.model_validate_json(source.read_text(encoding="utf-8"))
            except ValidationError as exc:
                _fail(f"Invalid canonical document JSON: {exc.errors()[0].get('msg', exc)}", code=2)
                raise AssertionError("unreachable") from None
            pdf_for_assets = pdf
            if pdf_for_assets is None and any(
                segment.type is SegmentType.picture for page in document.pages for segment in page.segments
            ):
                stderr.print("[yellow]Note:[/yellow] no --pdf given; picture crops will be placeholders.")
        else:
            analyze_options = _parse_analyze_options(
                layout=layout,
                ocr=ocr,
                ocr_lang=ocr_lang,
                tables=tables,
                table_model=table_model,
                formulas=formulas,
            )
            with _progress(_interactive()) as update:
                document = analyze_pdf(source, analyze_options, progress=update)
            pdf_for_assets = source
        result = convert_document(document, convert_options, pdf_path=pdf_for_assets)
        written = _write_conversion_result(result, output)
        if written is not None:
            path, asset_count = written
            suffix = f" (+{asset_count} image asset(s))" if asset_count else ""
            stderr.print(f"[green]Wrote[/green] {path}{suffix}")
        elif result.assets:
            stderr.print("[yellow]Note:[/yellow] image assets were not written to disk; use --embed-images or -o out/.")
    except AppError as exc:
        _fail(exc.message, detail=exc.detail)
    except OSError as exc:
        _fail(str(exc))


def _write_conversion_result(result: ConversionResult, output: Path | None) -> tuple[Path, int] | None:
    if str(output) == "-":
        if result.format == "zip":
            sys.stdout.buffer.write(result.content_bytes)
        else:
            sys.stdout.write(str(result.content))
        return None
    if result.format == "zip":
        if output is None:
            target = Path.cwd() / result.filename
        elif (output.exists() and output.is_dir()) or str(output).endswith((os.sep, "/")):
            target = output / result.filename
        else:
            target = output
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(result.content_bytes)
        return target, 0

    text = str(result.content)
    if output is None:
        sys.stdout.write(text)
        return None
    is_directory = (
        (output.exists() and output.is_dir())
        or str(output).endswith((os.sep, "/"))
        or output.suffix == ""
    )
    if is_directory:
        target_dir = output
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / result.filename
    else:
        target_dir = output.parent if str(output.parent) not in {"", "."} else Path.cwd()
        target = output
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    asset_count = 0
    base = target_dir.resolve()
    for relative, data in result.assets.items():
        asset_path = (target_dir / relative).resolve()
        if not asset_path.is_relative_to(base):
            continue
        asset_path.parent.mkdir(parents=True, exist_ok=True)
        asset_path.write_bytes(data)
        asset_count += 1
    return target, asset_count


@app.command("ocr")
def ocr_command(
    pdf: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True, help="Input PDF file."),
    output: Path | None = typer.Option(None, "-o", "--output", help="Searchable PDF output path (default: <name>-ocr.pdf)."),
    lang: str = typer.Option("en", "--lang", help="OCR language code (en, zh, ko, ja, fr, de, es, ar, ru, ...)."),
    lines_json: Path | None = typer.Option(None, "--json", help="Also write recognised lines and boxes as JSON."),
) -> None:
    """OCR a PDF and write a searchable PDF with an invisible text layer."""
    try:
        resolve_ocr_language(lang)
    except ValueError as exc:
        _fail(str(exc), code=2)
    settings = get_settings()
    target = output or pdf.with_name(f"{pdf.stem}-ocr.pdf")
    try:
        with _progress(_interactive()) as update:
            result = run_ocr_pdf(
                pdf,
                lang,
                dpi=settings.ocr_dpi,
                threads=settings.onnx_threads or 4,
                model_root_dir=settings.model_dir / "rapidocr",
                progress=update,
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        build_searchable_pdf(pdf, result, target)
        if lines_json is not None:
            lines_json.parent.mkdir(parents=True, exist_ok=True)
            lines_json.write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        line_count = sum(len(page.lines) for page in result.pages)
        stderr.print(
            f"[green]Wrote[/green] {target} ({page_count(target)} page(s), {line_count} line(s), {result.duration_ms} ms)"
        )
        if lines_json is not None:
            stderr.print(f"[green]Wrote[/green] {lines_json}")
    except AppError as exc:
        _fail(exc.message, detail=exc.detail)
    except OSError as exc:
        _fail(str(exc))


@models_app.command("list")
def models_list_command(
    json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON."),
) -> None:
    """List known models and whether they are cached locally."""
    settings = get_settings()
    entries = list_models(settings)
    if json_output:
        sys.stdout.write(json.dumps({"models": [entry.as_dict() for entry in entries], "model_dir": str(settings.model_dir)}, indent=2) + "\n")
        return
    table = Table(title="Paperstruct models", header_style="bold", title_style="bold")
    table.add_column("Name")
    table.add_column("Kind")
    table.add_column("Cached")
    table.add_column("Size", justify="right")
    table.add_column("Path / repo", style="dim")
    for entry in entries:
        size = f"{entry.size_bytes / 1_000_000:.1f} MB" if entry.size_bytes else "-"
        cache_label = "[green]yes[/green]" if entry.cached else "[yellow]no[/yellow]"
        if entry.kind == "layout" and not entry.cached:
            cache_label = "[yellow]downloads on first use[/yellow]"
        table.add_row(entry.name, entry.kind, cache_label, size, entry.repo_id or entry.path or "-")
    stdout.print(table)
    stdout.print(f"[dim]Cache: {settings.model_dir}[/dim]")


@models_app.command("download")
def models_download_command(
    name: str = typer.Argument(
        "pp-doclayout-v4",
        help="Model to download: pp-doclayout-v4, rapid-latex-ocr or table-model.",
    ),
) -> None:
    """Download and verify a model into the user cache."""
    settings = get_settings()
    lower = name.strip().lower()
    try:
        if lower in {"pp-doclayout-v4", "layout", "v4", "default"}:
            with _progress(_interactive()) as update:
                update(10, "Downloading", "PP-DocLayoutV4 (153 MB) from Hugging Face")
                path = ensure_layout_model(settings)
                update(100, "Done", "Model cached")
            stdout.print(f"[green]Ready[/green] {path} ({path.stat().st_size / 1_000_000:.1f} MB)")
        elif lower in {"rapid-latex-ocr", "formula", "latex"}:
            if not formula_available():
                _fail("Formula extra is not installed. Run `uv sync --extra formula`.", code=2)
            with _progress(_interactive()) as update:
                update(10, "Downloading", "RapidLaTeXOCR ONNX models (~171 MB)")
                paths = ensure_formula_models(settings)
                update(100, "Done", "Models cached")
            total = sum(path.stat().st_size for path in paths.values())
            stdout.print(f"[green]Ready[/green] {len(paths)} files in {settings.model_dir / 'rapid-latex-ocr'} ({total / 1_000_000:.1f} MB)")
        elif lower in {"table-model", "table", "slanet-plus", "rapid-table"}:
            if not table_model_available():
                _fail("Table extra is not installed. Run `uv sync --extra tables`.", code=2)
            with _progress(_interactive()) as update:
                update(10, "Downloading", "SLANet-Plus table model (~8 MB)")
                path = ensure_table_model(settings)
                update(100, "Done", "Model cached")
            stdout.print(f"[green]Ready[/green] {path} ({path.stat().st_size / 1_000_000:.1f} MB)")
        else:
            _fail(
                f"Unknown model {name!r}. Known: pp-doclayout-v4, rapid-latex-ocr, table-model.",
                code=2,
            )
    except AppError as exc:
        _fail(exc.message, detail=exc.detail)


@app.command("doctor")
def doctor_command(
    json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON."),
) -> None:
    """Check the local installation, cache and optional AI availability."""
    from paperstruct.providers import create_ai_provider

    settings = get_settings()
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str, *, required: bool = True) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail, "required": required})

    version_ok = (3, 11) <= sys.version_info[:2] < (3, 13)
    add("python", version_ok, f"{sys.version.split()[0]} (requires 3.11 or 3.12)")
    try:
        settings.ensure_directories()
        probe = settings.data_dir / ".doctor-write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        dirs_ok = os.access(settings.data_dir, os.W_OK) and os.access(settings.cache_dir, os.W_OK)
        add("directories", dirs_ok, f"data={settings.data_dir}; cache={settings.cache_dir}")
    except Exception as exc:
        add("directories", False, f"cannot write: {exc}")
    try:
        import pdfplumber  # noqa: F401
        import pypdf  # noqa: F401
        import pypdfium2  # noqa: F401

        add("pdf stack", True, "pdfplumber, pypdf, pypdfium2 importable")
    except Exception as exc:
        add("pdf stack", False, f"import failed: {exc}")
    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
        gpu = "CUDAExecutionProvider" in providers
        add(
            "onnxruntime",
            True,
            f"{ort.__version__}; providers={', '.join(providers)}; CUDA={'yes' if gpu else 'no'}",
        )
    except Exception as exc:
        add("onnxruntime", False, f"import failed: {exc}")
    try:
        import rapidocr

        add("ocr", True, f"RapidOCR {getattr(rapidocr, '__version__', 'installed')} ({len(SUPPORTED_OCR_LANGUAGES)} language presets)")
    except Exception as exc:
        add("ocr", False, f"RapidOCR import failed: {exc}")
    model = layout_model_info(settings)
    add(
        "layout model",
        model.cached,
        f"cached at {model.path}" if model.cached else f"not cached yet; downloads on first use to {model.path}",
        required=False,
    )
    formula_installed = formula_available()
    add(
        "formula extra",
        formula_installed,
        "RapidLaTeXOCR available" if formula_installed else "optional: install with `uv sync --extra formula`",
        required=False,
    )
    table_installed = table_model_available()
    add(
        "table model extra",
        table_installed,
        "RapidTable SLANet-Plus available" if table_installed else "optional: install with `uv sync --extra tables`",
        required=False,
    )
    ai_status = create_ai_provider(settings).status()
    ai_ok = bool(ai_status["ready"])
    location = ai_status.get("url") or ai_status.get("provider")
    models_preview = ", ".join(ai_status["models"][:5])
    if len(ai_status["models"]) > 5:
        models_preview += f", … (+{len(ai_status['models']) - 5})"
    add(
        f"ai · {ai_status['provider_name']} (optional)",
        ai_ok,
        (
            f"{location}: {models_preview or '(no models listed)'}"
            if ai_ok
            else f"{location}: {ai_status['error']}"
        ),
        required=False,
    )
    ui_index = (settings.web_dist or Path(__file__).resolve().parent / "web" / "dist") / "index.html"
    add("web ui", ui_index.exists(), str(ui_index if ui_index.exists() else "not built; run `cd frontend && npm run build`"), required=False)

    core_ok = all(check["ok"] for check in checks if check["required"])
    if json_output:
        sys.stdout.write(json.dumps({"ok": core_ok, "version": __version__, "checks": checks}, indent=2) + "\n")
    else:
        table = Table(title=f"Paperstruct doctor · v{__version__}", header_style="bold", title_style="bold")
        table.add_column("Status")
        table.add_column("Check")
        table.add_column("Detail")
        for check in checks:
            symbol = "[green]✓[/green]" if check["ok"] else ("[red]✗[/red]" if check["required"] else "[yellow]![/yellow]")
            table.add_row(symbol, check["name"], check["detail"])
        stdout.print(table)
        stdout.print("[green]Core checks passed.[/green]" if core_ok else "[red]Some required checks failed.[/red]")
    if not core_ok:
        raise typer.Exit(code=1)


@app.command("mcp")
def mcp_command() -> None:
    """Start the local stdio MCP server for AI clients (Claude, Cursor, Codex, OpenCode, ...)."""
    from paperstruct.mcp_server import run_stdio

    try:
        run_stdio(get_settings())
    except KeyboardInterrupt:
        raise typer.Exit(code=130) from None


@app.command("serve")
def serve_command(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host (use 0.0.0.0 in containers)."),
    port: int = typer.Option(8763, "--port", help="Bind port."),
    reload: bool = typer.Option(False, "--reload", help="Auto-reload for development."),
    log_level: str | None = typer.Option(None, "--log-level", help="Logging level (default from PAPERSTRUCT_LOG_LEVEL)."),
) -> None:
    """Start the REST API and web UI."""
    import uvicorn

    settings = get_settings()
    level = (log_level or settings.log_level or "INFO").upper()
    logging.basicConfig(level=getattr(logging, level, logging.INFO), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("paperstruct").setLevel(getattr(logging, level, logging.INFO))
    stderr.print(f"[bold]Paperstruct[/bold] v{__version__} → [cyan]http://{host}:{port}[/cyan]  [dim](docs: /docs)[/dim]")
    if reload:
        uvicorn.run(
            "paperstruct.api:create_app",
            factory=True,
            host=host,
            port=port,
            reload=True,
            log_level=level.lower(),
        )
    else:
        from paperstruct.api import create_app

        uvicorn.run(create_app(settings), host=host, port=port, log_level=level.lower())


def main() -> None:
    app()


if __name__ == "__main__":
    main()
