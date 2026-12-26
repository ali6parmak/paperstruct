"""Local stdio MCP server exposing Paperstruct as tools for AI clients.

The server is a thin adapter over the same Python library, SQLite storage and
converters used by the CLI and REST API.  It does not open a network port or
require ``paperstruct serve`` to be running.  Stdout is reserved for MCP
JSON-RPC traffic; logs and progress messages go to stderr.
"""

from __future__ import annotations

import logging
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import ValidationError

from paperstruct.ai import retrieve_chunks
from paperstruct.config import Settings, get_settings
from paperstruct.convert import convert_document
from paperstruct.errors import AppError
from paperstruct.ingest import validate_pdf_file
from paperstruct.pipeline import analyze_pdf
from paperstruct.schema import AnalyzeOptions, ConvertFormat, ConvertOptions, Document, Segment, SegmentType
from paperstruct.storage import Storage

logger = logging.getLogger(__name__)

MAX_TEXT_PER_RESULT = 1400
MAX_EXCERPT = 1200

MCP_INSTRUCTIONS = (
    "Local-first PDF understanding with Paperstruct. "
    "Use analyze_pdf with a local PDF path to extract layout and create a stored document, "
    "search_document for relevant passages with page/segment citations, and export_document "
    "to write Markdown, HTML, JSON or zip files to disk. "
    "Prefer search_document and compact summaries over dumping complete documents into context. "
    "Analyzed documents persist in the same local library shown in the Paperstruct web UI."
)


def _format_tool_error(exc: AppError) -> str:
    if exc.code:
        return f"{exc.message} (code: {exc.code})"
    return exc.message


def _segment_text(segment: Segment) -> str:
    text = segment.text.strip()
    if not text and segment.type is SegmentType.formula and segment.latex:
        text = segment.latex.strip()
    return text


def _document_summary(document: Document) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    for page in document.pages:
        for segment in page.segments:
            counts[segment.type.value] += 1
    analysis = document.analysis
    payload: dict[str, Any] = {
        "document_id": document.id,
        "filename": document.filename,
        "title": document.title,
        "page_count": document.page_count,
        "segment_count": sum(counts.values()),
        "segment_counts": dict(sorted(counts.items())),
        "analysis": (
            {
                "backend": analysis.backend,
                "model": analysis.model,
                "device": analysis.device,
                "duration_ms": analysis.duration_ms,
                "ocr_pages": analysis.ocr_pages,
                "table_model": analysis.table_model,
                "warnings": analysis.warnings,
            }
            if analysis is not None
            else None
        ),
        "created_at": document.created_at.isoformat(),
        "updated_at": document.updated_at.isoformat(),
    }
    return payload


def _summarize_document(document: Document) -> dict[str, Any]:
    payload = _document_summary(document)
    headings: list[dict[str, Any]] = []
    for page in document.pages:
        for segment in sorted(page.segments, key=lambda item: item.reading_order):
            if segment.type in {SegmentType.title, SegmentType.section_header}:
                text = _segment_text(segment)
                if not text:
                    continue
                headings.append(
                    {
                        "page": page.number,
                        "segment_id": segment.id,
                        "type": segment.type.value,
                        "level": segment.level,
                        "text": text[:240],
                    }
                )
                if len(headings) >= 60:
                    break
        if len(headings) >= 60:
            break
    payload["headings"] = headings
    payload["toc"] = [
        {"title": entry.title, "page": entry.page, "level": entry.level}
        for entry in document.toc[:80]
    ]
    return payload


def _single_page_text(
    document: Document,
    page_number: int,
    *,
    max_chars: int,
) -> dict[str, Any]:
    page = next((item for item in document.pages if item.number == page_number), None)
    if page is None:
        raise ToolError(f"Page {page_number} does not exist (document has {document.page_count} page(s)).")
    segments: list[dict[str, Any]] = []
    used = 0
    truncated = False
    for segment in sorted(page.segments, key=lambda item: item.reading_order):
        if segment.type is SegmentType.picture:
            continue
        text = _segment_text(segment)
        if not text:
            continue
        remaining = max_chars - used
        if remaining <= 0:
            truncated = True
            break
        clipped = text[:remaining]
        if len(clipped) < len(text):
            truncated = True
        segments.append(
            {
                "segment_id": segment.id,
                "type": segment.type.value,
                "reading_order": segment.reading_order,
                "text": clipped,
            }
        )
        used += len(clipped)
    return {
        "document_id": document.id,
        "page": page.number,
        "width": page.width,
        "height": page.height,
        "rotation": page.rotation,
        "ocr_used": page.ocr_used,
        "segment_count": len(page.segments),
        "segments": segments,
        "truncated": truncated,
    }


def _write_export(
    result_content: str | bytes,
    *,
    result_format: ConvertFormat,
    filename: str,
    media_type: str,
    assets: dict[str, bytes],
    output_path: str | None,
) -> dict[str, Any]:
    if output_path is not None and str(output_path).strip():
        requested = Path(str(output_path).strip()).expanduser()
        if not requested.is_absolute():
            requested = Path.cwd() / requested
        raw = str(output_path).strip()
        is_directory = (
            (requested.exists() and requested.is_dir())
            or raw.endswith(("/", "\\"))
            or requested.suffix == ""
        )
        target = requested / filename if is_directory else requested
    else:
        target = Path.cwd() / filename

    target.parent.mkdir(parents=True, exist_ok=True)
    excerpt: str | None
    if result_format is ConvertFormat.zip:
        assert isinstance(result_content, bytes)
        target.write_bytes(result_content)
        content_size = len(result_content)
        excerpt = None
    else:
        assert isinstance(result_content, str)
        target.write_text(result_content, encoding="utf-8")
        content_size = len(result_content.encode("utf-8"))
        excerpt = result_content[:MAX_EXCERPT]

    written_assets: list[str] = []
    base = target.parent.resolve()
    for relative, data in sorted(assets.items()):
        asset_path = (target.parent / relative).resolve()
        if not asset_path.is_relative_to(base):
            continue
        asset_path.parent.mkdir(parents=True, exist_ok=True)
        asset_path.write_bytes(data)
        written_assets.append(str(asset_path))

    return {
        "path": str(target.resolve()),
        "filename": target.name,
        "format": result_format.value,
        "media_type": media_type,
        "bytes": content_size,
        "assets": written_assets,
        "excerpt": excerpt,
        "truncated_excerpt": excerpt is not None and len(result_content) > MAX_EXCERPT,
    }


def create_mcp_server(settings: Settings | None = None) -> FastMCP:
    """Create the Paperstruct MCP server bound to one Settings/Storage instance."""
    active_settings = settings or get_settings()
    active_settings.ensure_directories()
    storage = Storage(active_settings)

    server = FastMCP(
        "Paperstruct",
        instructions=MCP_INSTRUCTIONS,
        log_level="WARNING",
    )

    @server.tool(
        name="list_documents",
        description="List PDF documents already stored in this Paperstruct library.",
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def list_documents(limit: int = 20) -> dict[str, Any]:
        if limit < 1 or limit > 100:
            raise ToolError("limit must be between 1 and 100.")
        records = storage.list_documents(limit=limit)
        return {
            "documents": [
                {
                    "document_id": record.id,
                    "filename": record.filename,
                    "title": record.title,
                    "page_count": record.page_count,
                    "status": record.status,
                    "created_at": record.created_at,
                    "updated_at": record.updated_at,
                }
                for record in records
            ],
            "total": len(records),
        }

    @server.tool(
        name="analyze_pdf",
        description=(
            "Analyze and store a local PDF file. Returns a compact document summary with document_id. "
            "Use absolute paths when possible. The default neural layout model downloads ~153 MB on "
            "first use; select layout='heuristic' for an offline, model-free pass. Set tables/formulas "
            "to false to skip optional structure recognition. Long documents may take a while."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=False,
            openWorldHint=True,
        ),
    )
    def analyze_document(
        path: str,
        layout: Literal["pp-doclayout-v4", "heuristic"] = "pp-doclayout-v4",
        ocr: Literal["auto", "always", "never"] = "auto",
        ocr_lang: str = "auto",
        tables: bool = True,
        table_model: Literal["auto", "always", "never"] = "auto",
        formulas: bool = True,
    ) -> dict[str, Any]:
        source = Path(path).expanduser().resolve()
        if not source.exists():
            raise ToolError(f"PDF file not found: {source}")
        if not source.is_file():
            raise ToolError(f"Path is not a file: {source}")
        size = source.stat().st_size
        if active_settings.max_upload_mb is not None:
            max_bytes = active_settings.max_upload_mb * 1024 * 1024
            if size > max_bytes:
                raise ToolError(
                    f"PDF is {size} bytes, exceeding the configured {active_settings.max_upload_mb} MB limit."
                )
        try:
            options = AnalyzeOptions.model_validate(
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
            first = exc.errors()[0] if exc.errors() else {}
            location = ".".join(str(part) for part in first.get("loc", []))
            message = str(first.get("msg", exc))
            raise ToolError(f"Invalid option {location}: {message}" if location else message) from None

        temp_root = Path(tempfile.mkdtemp(prefix="mcp-upload-", dir=active_settings.tmp_dir))
        temp_copy = temp_root / "source.pdf"
        record = None
        last_logged = {"bucket": -1}

        def progress(percent: float, stage: str, message: str = "") -> None:
            bucket = int(max(0.0, min(100.0, percent)) // 25)
            if bucket != last_logged["bucket"]:
                last_logged["bucket"] = bucket
                logger.info("MCP analyze %s: %s%% %s%s", source.name, int(percent), stage, f" — {message}" if message else "")

        try:
            shutil.copyfile(source, temp_copy)
            page_count = validate_pdf_file(temp_copy, max_pages=active_settings.max_pages)
            record = storage.save_upload_file(source.name, temp_copy, page_count)
            stored_source = storage.source_pdf_path(record.id)
            document = analyze_pdf(
                stored_source,
                options,
                settings=active_settings,
                document_id=record.id,
                filename=record.filename,
                progress=progress,
            )
            saved = storage.save_analysis(document, options=options.model_dump(mode="json"))
            return _summarize_document(saved)
        except AppError as exc:
            if record is not None:
                try:
                    storage.delete_document(record.id)
                except Exception:
                    logger.exception("Failed to clean up failed MCP upload %s", record.id)
            raise ToolError(_format_tool_error(exc)) from None
        except ValidationError as exc:
            if record is not None:
                try:
                    storage.delete_document(record.id)
                except Exception:
                    logger.exception("Failed to clean up failed MCP upload %s", record.id)
            raise ToolError(str(exc)) from None
        finally:
            shutil.rmtree(temp_root, ignore_errors=True)

    @server.tool(
        name="get_document_summary",
        description=(
            "Return compact metadata, segment counts, headings, bookmarks and analysis warnings for "
            "an analyzed document. Does not dump the full canonical JSON."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def get_document_summary(document_id: str) -> dict[str, Any]:
        try:
            document = storage.get_document(document_id)
        except AppError as exc:
            raise ToolError(_format_tool_error(exc)) from None
        return _summarize_document(document)

    @server.tool(
        name="search_document",
        description=(
            "Find relevant passages in an analyzed document using Paperstruct's local lexical retrieval. "
            "Returns page, segment_id, segment type, text excerpt and score for citations. "
            "If query is empty and page is given, returns the page's ordered text segments instead. "
            "Set page to focus retrieval on one page (1-based)."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def search_document(
        document_id: str,
        query: str = "",
        top_k: int = 5,
        page: int | None = None,
    ) -> dict[str, Any]:
        if top_k < 1 or top_k > 20:
            raise ToolError("top_k must be between 1 and 20.")
        cleaned_query = query.strip()
        if not cleaned_query and page is None:
            raise ToolError("Provide a non-empty query or a page number.")
        try:
            document = storage.get_document(document_id)
        except AppError as exc:
            raise ToolError(_format_tool_error(exc)) from None
        if page is not None and (page < 1 or page > document.page_count):
            raise ToolError(f"Page {page} does not exist (document has {document.page_count} page(s)).")
        if not cleaned_query:
            assert page is not None
            return _single_page_text(document, page, max_chars=8000)

        target = document
        if page is not None:
            target = document.model_copy(
                update={"pages": [item for item in document.pages if item.number == page]}
            )
        chunks = retrieve_chunks(target, cleaned_query, top_k=top_k)
        results: list[dict[str, Any]] = []
        for chunk in chunks:
            text = chunk.text
            if len(text) > MAX_TEXT_PER_RESULT:
                text = text[:MAX_TEXT_PER_RESULT] + "…"
            results.append(
                {
                    "page": chunk.page,
                    "segment_id": chunk.segment_id,
                    "type": chunk.segment_type,
                    "text": text,
                    "score": chunk.score,
                }
            )
        return {
            "document_id": document_id,
            "query": cleaned_query,
            "page": page,
            "results": results,
            "note": None if results else "No relevant segments found in this document.",
        }

    @server.tool(
        name="export_document",
        description=(
            "Export an analyzed document to a local file without re-analyzing it. Formats: markdown "
            "(alias md), html, json or zip. Writes the file to output_path (file or directory; defaults "
            "to the current working directory) and returns the absolute path, size and a short excerpt. "
            "Picture assets are written next to the file unless embed_images=true or format=zip."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def export_document(
        document_id: str,
        format: str = "markdown",
        output_path: str | None = None,
        toc: bool = False,
        embed_images: bool = False,
    ) -> dict[str, Any]:
        aliases = {"md": "markdown", "markdown": "markdown", "html": "html", "json": "json", "zip": "zip"}
        normalized = aliases.get(format.strip().lower())
        if normalized is None:
            raise ToolError("Unsupported format. Choose markdown (md), html, json or zip.")
        try:
            document = storage.get_document(document_id)
            source = storage.source_pdf_path(document_id)
        except AppError as exc:
            raise ToolError(_format_tool_error(exc)) from None
        try:
            options = ConvertOptions(
                format=ConvertFormat(normalized),
                toc=toc,
                embed_images=embed_images,
            )
            result = convert_document(document, options, pdf_path=source)
        except AppError as exc:
            raise ToolError(_format_tool_error(exc)) from None
        except ValidationError as exc:
            raise ToolError(str(exc)) from None
        return _write_export(
            result.content,
            result_format=ConvertFormat(normalized),
            filename=result.filename,
            media_type=result.media_type,
            assets=result.assets,
            output_path=output_path,
        )

    return server


def run_stdio(settings: Settings | None = None) -> None:
    """Run the Paperstruct MCP server over stdio (blocking)."""
    active_settings = settings or get_settings()
    level_name = (active_settings.log_level or "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    logging.getLogger("paperstruct").setLevel(level)
    server = create_mcp_server(active_settings)
    server.run(transport="stdio")


def main() -> None:
    run_stdio()


if __name__ == "__main__":
    main()
