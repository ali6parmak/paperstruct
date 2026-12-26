# Paperstruct

[![CI](https://github.com/ali6parmak/paperstruct/actions/workflows/ci.yml/badge.svg)](https://github.com/ali6parmak/paperstruct/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab.svg)](pyproject.toml)
[![Docker Hub](https://img.shields.io/docker/v/ali6parmak/paperstruct?label=docker%20hub&sort=semver)](https://hub.docker.com/r/ali6parmak/paperstruct)
[![M8ven Score](https://m8ven.ai/badge/mcp/ali6parmak-paperstruct-8fcvtg?v=c0533f4149aee22cffc1bd1cc915ceb1)](https://m8ven.ai/mcp/ali6parmak-paperstruct-8fcvtg?s=readme)

**Turn any PDF into structured, readable content.**

Paperstruct is a self-hostable document understanding service: a Python library, CLI, REST API and browser workspace that finds page layout, reading order, text, tables and formulas, lets you correct the result visually, and exports clean Markdown, HTML, JSON or a complete zip. It runs locally on CPU out of the box, uses CUDA automatically when available, and treats AI as an optional layer — never a requirement.

<p align="center">
  <img src="docs/screenshots/workspace-inspect.png" alt="Paperstruct workspace with PDF overlay, region inspector and typography" width="920">
</p>

<p align="center"><sub>PDF.js viewer + colour-coded layout overlay · inspect, edit and export — all from one local server.</sub></p>

## What it does

| | |
|---|---|
| **Accurate layout** | PP-DocLayoutV4 ONNX detects 25 layout classes in PDF points and returns model-native reading order. Every region is editable in the browser. |
| **Clean content** | Real word-level text extraction, paragraph reflow, CJK spacing, dehyphenation, links, table HTML (digital grids plus optional SLANet-Plus OCR fallback), LaTeX formulas and heading hierarchy. |
| **Scans become text** | RapidOCR (PP-OCRv5 ONNX) runs automatically on pages without a text layer and produces searchable PDFs with an invisible text layer. |
| **Predictable exports** | Markdown, standalone HTML, canonical JSON (`schema_version: "1.0"`) and a deterministic zip with `_pictures/`. Conversion works from stored segments without re-analysing. |
| **A real workspace** | Drag-and-drop upload, job progress, page overlay viewer, type filters, move/resize/draw/relabel/delete regions, reading-order editing, live HTML preview, document library and exports. |
| **Optional AI, your provider** | Ollama (local default), OpenAI, OpenRouter, OpenCode, Anthropic/Claude or any OpenAI-compatible endpoint for document-grounded chat with clickable citations, structure-preserving translation and opt-in AI review. Clearly disabled with an actionable error when unavailable. |
| **Local MCP server** | `paperstruct mcp` exposes analyze, search, summary and export tools to Claude Desktop, Cursor, Codex, OpenCode and other MCP clients over stdio — no extra port, API server or API key required. |
| **Boring operations** | Lazy model loading, models cached under `~/.cache/paperstruct`, per-request temp dirs, SQLite-backed jobs, concurrency-safe state, actionable JSON errors, no Redis or vector database. |

<p align="center">
  <img src="docs/screenshots/landing.png" alt="Paperstruct landing page" width="44%"> <img src="docs/screenshots/preview.png" alt="Side-by-side PDF and rendered HTML preview" width="44%">
</p>

<p align="center">
  <img src="docs/screenshots/assistant.png" alt="Document assistant with grounded citations" width="44%"> <img src="docs/screenshots/library.png" alt="Document library with recent uploads" width="44%">
</p>

## Quickstart

Requirements: **Python 3.11 or 3.12** and [uv](https://docs.astral.sh/uv/). A built web UI is included in the package, so Node is only needed if you change the frontend.

```bash
git clone https://github.com/ali6parmak/paperstruct.git
cd paperstruct
uv sync
uv run paperstruct serve
```

Open **http://127.0.0.1:8763** for the UI and **http://127.0.0.1:8763/docs** for the OpenAPI docs.

- On first neural analysis Paperstruct downloads the 153 MB PP-DocLayoutV4 ONNX model to `~/.cache/paperstruct/models` and verifies its SHA-256. Later runs are offline.
- On CPU, layout inference takes about 1.6 s/page and full analysis roughly 2–4 s/page; on an RTX 4070 Ti SUPER with ONNX Runtime GPU it drops to ~52 ms/page for layout. CUDA is used automatically when `onnxruntime-gpu` is installed.
- Try the bundled sample: `examples/sample.pdf` (or `examples/table.pdf`).

### Optional extras

```bash
# LaTeX recognition for formula regions (~171 MB ONNX models cached on first formula crop)
uv sync --extra formula

# Optional SLANet-Plus table structure recognition for scanned/complex tables (~8 MB ONNX model)
uv sync --extra tables

# Or install both extras together
uv sync --extra formula --extra tables

# CUDA inference (replace the CPU runtime; don't install both wheels)
uv pip uninstall onnxruntime && uv pip install "onnxruntime-gpu>=1.20,<2"
uv run paperstruct doctor          # reports the active ONNX providers
```

### Docker

```bash
# Published image (models download lazily into the cache volume)
docker run --rm -p 8763:8763 \
  -v paperstruct-data:/data -v paperstruct-cache:/cache \
  ali6parmak/paperstruct:latest

# Or build and run the full stack locally
docker compose up --build
# API + UI: http://127.0.0.1:8763  ·  data/cache in named volumes
```

Optional local AI with Ollama in the same stack:

```bash
docker compose --profile ai up --build -d
docker compose exec ollama ollama pull llama3.2
```

GPU inference (requires NVIDIA Container Toolkit):

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

Models are never baked into the image; they live in the `/cache` volume. The image includes the formula and table extras by default (their models still download lazily); pass `--build-arg INSTALL_FORMULA=0` or `--build-arg INSTALL_TABLES=0` to drop either. The default AI provider is local Ollama through the optional `ai` profile. To use a hosted provider with Docker, set `PAPERSTRUCT_AI_PROVIDER`, `PAPERSTRUCT_AI_MODEL` and `PAPERSTRUCT_AI_API_KEY` on the `paperstruct` service; no key is needed in the browser image.

## CLI

```bash
# Analyse and inspect
uv run paperstruct analyze examples/sample.pdf -o sample.json
uv run paperstruct analyze examples/sample.pdf --json > sample.json
uv run paperstruct analyze examples/sample.pdf --layout heuristic --ocr never --no-formulas   # no model download

# Convert a PDF, or re-use stored segments without re-analysing
uv run paperstruct convert examples/sample.pdf -f markdown -o out/ --toc
uv run paperstruct convert sample.json --pdf examples/sample.pdf -f html -o out.html --embed-images
uv run paperstruct convert examples/table.pdf -f zip -o table.zip
uv run paperstruct analyze examples/table.pdf --table-model always -o table.json   # force SLANet-Plus table structure

# OCR a scan and write a searchable PDF
uv run paperstruct ocr examples/sample.pdf --lang en -o sample-ocr.pdf --json lines.json

# Operations
uv run paperstruct models list
uv run paperstruct models download pp-doclayout-v4
uv run paperstruct models download table-model
uv run paperstruct doctor
uv run paperstruct mcp                  # local stdio server for MCP AI clients
uv run paperstruct serve --host 0.0.0.0 --port 8763
```

Exit codes: `0` success, `1` operational/API failure, `2` invalid option or input. `--json` output is pure JSON on stdout; human progress goes to stderr.

## MCP server (Claude, Cursor, Codex, OpenCode, ...)

Paperstruct can run as a local **stdio Model Context Protocol server**. The AI client launches the process and calls Paperstruct tools; no web port is opened, no API key is required and `paperstruct serve` does not need to be running.

```bash
# develop from this clone (put your clone path in the client config below)
uv run paperstruct mcp
```

Available MCP tools:

| Tool | What it does |
|---|---|
| `analyze_pdf` | Analyze a local PDF path and store it in the Paperstruct library; returns a compact summary + `document_id`. Accepts `layout` (`pp-doclayout-v4` or offline `heuristic`), OCR mode/language, tables/table-model and formulas options. |
| `list_documents` | List documents in the local Paperstruct library. |
| `get_document_summary` | Page count, segment counts, headings, bookmarks and warnings without dumping the full JSON. |
| `search_document` | Lexical retrieval with page + segment citations; optionally restrict to one page or fetch one page's ordered segments. |
| `export_document` | Write Markdown (`md`), HTML, JSON or zip to disk from stored segments without re-analyzing; returns the absolute path, size and a short excerpt. |

Example client configuration (Claude Desktop / Cursor / Codex / OpenCode MCP stdio config; replace the path):

```json
{
  "mcpServers": {
    "paperstruct": {
      "command": "uv",
      "args": ["--directory", "/path/to/paperstruct", "run", "paperstruct", "mcp"]
    }
  }
}
```

If Paperstruct is installed on your `PATH` (`uv tool install` or a normal venv), use:

```json
{
  "mcpServers": {
    "paperstruct": {
      "command": "paperstruct",
      "args": ["mcp"]
    }
  }
}
```

Then ask your AI client things like:

- "Analyze `/Users/me/Documents/report.pdf` and summarize its sections with page citations."
- "Search the stored document for the revenue table and quote the relevant cells."
- "Export that document as Markdown with a table of contents to `~/Desktop/report.md`."

Notes:

- The MCP process uses the same `PAPERSTRUCT_DATA_DIR` / `PAPERSTRUCT_CACHE_DIR` and SQLite library as the web UI. Documents analyzed through MCP appear in the library.
- Default neural analysis downloads the ~153 MB layout model on first use. Use `layout: "heuristic"` for a fast offline pass on digital PDFs.
- Stdout is reserved for MCP JSON-RPC; Paperstruct logs to stderr. No shell or arbitrary filesystem browser tool is exposed, and v1 has no delete/edit tools.
- Large PDFs run synchronously in the tool call. Keep documents reasonably sized or use the REST API's persistent job flow for very large files.

## Python library

```python
from paperstruct import AnalyzeOptions, ConvertOptions, analyze_pdf, convert_document

doc = analyze_pdf(
    "examples/sample.pdf",
    AnalyzeOptions(layout="pp-doclayout-v4", ocr="auto", ocr_lang="en"),
)
print(doc.title, doc.page_count)
for segment in doc.pages[0].segments:
    print(segment.reading_order, segment.type.value, segment.text[:60])

markdown = convert_document(doc, ConvertOptions(format="markdown", toc=True))
print(markdown.content)
```

`analyze_pdf` accepts a path or `bytes`; `convert_pdf` does both stages in one call. The document schema is versioned (`SCHEMA_VERSION = "1.0"`) and round-trips through JSON.

## REST API

All endpoints live under `/api/v1`; interactive OpenAPI docs are at `/docs`.

```bash
# 1. Upload — returns a document record (id, filename, page_count, status)
curl -sS -F "file=@examples/sample.pdf" http://127.0.0.1:8763/api/v1/documents

ID=...   # id from the response

# 2a. Analyse synchronously → canonical Document JSON (small docs)
curl -sS -X POST "http://127.0.0.1:8763/api/v1/documents/$ID/analyze" \
  -H "Content-Type: application/json" \
  -d '{"layout":"pp-doclayout-v4","ocr":"auto","ocr_lang":"auto","tables":true,"table_model":"auto","formulas":true}' \
  -o sample.json

# 2b. Or request a background job (also automatic above the sync page limit) → 202 Job
curl -sS -X POST "http://127.0.0.1:8763/api/v1/documents/$ID/analyze?async=true" \
  -H "Content-Type: application/json" -d '{"ocr":"auto","formulas":false}'
curl -sS "http://127.0.0.1:8763/api/v1/jobs/$JOB_ID"       # status, progress, stage, result

# 3. Inspect / edit
curl -sS "http://127.0.0.1:8763/api/v1/documents/$ID" -o doc.json
curl -sS -X PUT "http://127.0.0.1:8763/api/v1/documents/$ID" \
  -H "Content-Type: application/json" --data-binary @doc.json

# 4. Export — returns the file with the right media type and Content-Disposition
curl -sS -X POST "http://127.0.0.1:8763/api/v1/documents/$ID/convert" \
  -H "Content-Type: application/json" -d '{"format":"markdown","toc":true}' -o sample.md
curl -sS "http://127.0.0.1:8763/api/v1/documents/$ID/pages/1/image?dpi=144" -o page1.jpg

# 5. OCR job → downloadable searchable PDF
curl -sS -X POST "http://127.0.0.1:8763/api/v1/documents/$ID/ocr" \
  -H "Content-Type: application/json" -d '{"lang":"en"}'
curl -sS "http://127.0.0.1:8763/api/v1/jobs/$JOB_ID/artifact" -o sample-ocr.pdf

# 6. Optional AI (Ollama by default, or a configured hosted provider)
curl -sS -X POST "http://127.0.0.1:8763/api/v1/documents/$ID/chat" \
  -H "Content-Type: application/json" -d '{"question":"What is this document about?"}'
curl -sS -N -X POST "http://127.0.0.1:8763/api/v1/documents/$ID/chat/stream" \
  -H "Content-Type: application/json" -d '{"question":"Summarise the key points"}'   # SSE
curl -sS -X POST "http://127.0.0.1:8763/api/v1/documents/$ID/translate" \
  -H "Content-Type: application/json" -d '{"target_lang":"fr"}'
curl -sS -X POST "http://127.0.0.1:8763/api/v1/documents/$ID/ai/review" -d '{}'
```

Other useful endpoints: `GET /health`, `GET /info` (capabilities, ONNX providers, configured AI provider status), `GET /models`, `GET /documents`, `GET /documents/{id}/pdf`, `GET /documents/{id}/translations`, `GET /documents/{id}/translations/{translation_id}`, `GET /jobs`, `POST /jobs/{id}/cancel`, `DELETE /documents/{id}`.

**Response shapes are explicit.** Analyse returns a canonical `Document` when synchronous, or `202` + a `Job` when asynchronous or above `PAPERSTRUCT_SYNC_PAGE_LIMIT`. A job always carries `status`, `progress`, `stage`, `message`, `result`, `error` and optional `artifact_url`. `GET /documents/{id}` returns the canonical document with page image URLs; every page image is also available on demand.

**Errors** use one envelope and an `X-Request-ID` header:

```json
{
  "error": {"code": "invalid_pdf", "message": "File is not a PDF (missing %PDF- header).", "detail": null},
  "request_id": "3f9c1a2b7d4e"
}
```

Codes include `invalid_pdf`, `file_too_large`, `too_many_pages`, `document_not_found`, `document_not_analyzed`, `validation_error`, `model_unavailable`, `ocr_unavailable`, `invalid_language`, `ai_unavailable`, `model_not_found`, `ai_timeout`, `internal_error`.

## Web workspace

- **Drop zone / library** — drag any PDF in, watch upload and analysis stages, reopen recent documents with thumbnails, delete with confirmation.
- **Overlay viewer** — PDF.js canvas with colour-coded region boxes, per-type visibility chips, hover details (type, reading order, confidence, text source) and page/zoom/fit controls.
- **Edit mode** — drag boxes to move, eight resize handles, numeric bounding-box fields, draw new regions, relabel, edit text/table HTML/LaTeX, reorder reading order, delete. Changes stay local until **Save** (or export, which saves first).
- **Inspector** — reading-order list per page, segment counts and filters, confidence, source, text source, links count.
- **Preview** — server-rendered HTML export in a sandboxed iframe, side by side with the PDF; opening it saves pending edits.
- **Export** — Markdown, HTML, JSON or complete zip, optional table of contents; downloads use server-generated filenames.
- **Options** — choose layout backend, OCR mode/language, table structure mode (`auto` fallback, `always`, or digital-grid-only), formulas; re-analyse; run OCR and download the searchable PDF; translate and preview Markdown/HTML.
- **Translations** — completed translations are saved per document on the server. The topbar Translations library lists them with language, model and timestamp; open any saved translation to preview, copy or download translated Markdown, HTML or JSON, including after a server or browser restart. Individual translations can be deleted.
- **Resumable translation** — completed provider batches are cached by content-addressed key in SQLite, so a retried or restarted translation sends only unfinished blocks to the model. Opening a workspace with an active/recovered translation job resumes progress polling and opens the saved modal when complete.
- **Assistant** — when the configured AI provider is ready: streaming chat grounded in segments, citations that jump to the page and highlight the region, AI review suggestions with optional text apply, and clear unavailable states showing the provider error. Hosted providers are explicitly labelled.

Keyboard shortcuts: `E` edit mode · `N` draw region · `Esc` cancel/deselect · `Delete`/`Backspace` delete selected (edit mode) · `←`/`→` or `PageUp`/`PageDown` pages · `Ctrl/⌘+S` save.

<p align="center">
  <img src="docs/screenshots/translations.png" alt="Saved translations library with Open & export and delete actions" width="760">
</p>

<p align="center"><sub>Translations are persisted snapshots with their own library, preview/export modal and per-item delete.</sub></p>

## Architecture

```mermaid
flowchart LR
    PDF[PDF upload] --> ING[Ingest<br/>pdfplumber + pypdf]
    ING --> OCR{OCR needed?<br/>auto / always}
    OCR -->|RapidOCR| WORK
    OCR -->|digital text| WORK[Working pages]
    WORK --> LAYOUT[Layout backend<br/>PP-DocLayoutV4 ONNX or heuristic]
    LAYOUT --> POST[Postprocess<br/>word assignment · tables · links · headings]
    POST --> TABLE[Optional table structure<br/>RapidTable SLANet-Plus]
    TABLE --> FORM[Optional formula crops<br/>RapidLaTeXOCR]
    FORM --> DOC[(Canonical Document v1.0<br/>JSON in SQLite + source PDF)]
    DOC --> CONV[Converters<br/>Markdown / HTML / JSON / zip]
    DOC --> RAG[Lexical retrieval<br/>chunks + citations]
    RAG --> AI[Optional AI provider<br/>Ollama / OpenAI-compatible / Anthropic]
    DOC --> UI[Svelte workspace<br/>PDF.js + editable overlay]
    CONV --> UI
    AI --> UI
    DOC --> MCP[Local stdio MCP server<br/>analyze · search · export]
    RAG --> MCP
    CONV --> MCP
```

The pipeline is pure and composable (`ingest_pdf → layout backend → build_page → Document`), with one model registry and one converter layer shared by the CLI, library, API and worker. Nothing loads a model at import time; all state is per-instance/per-request.

| Module | Responsibility |
|---|---|
| `src/paperstruct/schema.py` | Canonical Pydantic models, validation, `AnalyzeOptions`, `ConvertOptions` |
| `src/paperstruct/ingest.py` | PDF validation, word boxes/styles, tables, links, outline, metadata, rotation |
| `src/paperstruct/layout.py` | `PPDocLayoutV4Backend` (ONNX, batch-1) + `HeuristicBackend`; shared `LayoutBackend` protocol |
| `src/paperstruct/postprocess.py` | Word→segment assignment, orphan text preservation, table matching, levels/title promotion |
| `src/paperstruct/text.py` | Line grouping, CJK-aware spacing, paragraph breaks, dehyphenation, link spans |
| `src/paperstruct/ocr.py` | Explicit language routing, RapidOCR cache, searchable PDF text overlay |
| `src/paperstruct/formulas.py` | Optional RapidLaTeXOCR models, cache/checksum, LaTeX crop recognition |
| `src/paperstruct/table_models.py` | Optional RapidTable SLANet-Plus ONNX table structure recognition, cache/checksum, HTML normalisation |
| `src/paperstruct/convert.py` | Markdown/HTML/JSON/zip rendering, sanitisation, image crops, TOC, link anchors |
| `src/paperstruct/providers.py` | Ollama, OpenAI-compatible (OpenAI/OpenRouter/OpenCode/custom) and Anthropic clients |
| `src/paperstruct/ai.py` | Grounded retrieval, chat, translation, review and cache keys |
| `src/paperstruct/storage.py` / `jobs.py` | SQLite documents/jobs/cache, persistent worker thread, built-in job handlers |
| `src/paperstruct/api.py` / `cli.py` | FastAPI app factory, error/request-id middleware, Typer CLI |
| `src/paperstruct/mcp_server.py` | Local stdio MCP adapter exposing analysis/search/summary/export tools over the same library and storage |
| `frontend/` | Svelte 5 + Vite + TypeScript + pdf.js; builds into `src/paperstruct/web/dist` |

### Canonical document

Coordinates are **PDF points (1/72 inch)** with a **top-left origin in visual page orientation**; `Page.width`/`height` are visual dimensions. Reading order is zero-based within each page. Segment ids are stable (`p1-s3`) and unique across the document.

```json
{
  "schema_version": "1.0",
  "id": "07696ab583924f7e9db7391ff0da8f34",
  "filename": "sample.pdf",
  "title": "Document Big Centered Title",
  "page_count": 1,
  "metadata": {"pdf": {"producer": "Skia/PDF m117"}},
  "toc": [],
  "pages": [{
    "number": 1, "width": 612.0, "height": 792.0, "rotation": 0,
    "image": "/api/v1/documents/0769.../pages/1/image", "ocr_used": false,
    "segments": [{
      "id": "p1-s0", "page": 1, "type": "title",
      "bbox": {"x0": 181.8, "y0": 73.1, "x1": 430.9, "y1": 94.3},
      "text": "Document Big Centered Title",
      "html": null, "latex": null,
      "reading_order": 0, "confidence": 0.71,
      "source": "pp-doclayout-v4", "raw_label": "paragraph_title",
      "text_source": "pdf", "level": 1, "links": []
    }]
  }],
  "analysis": {
    "backend": "pp-doclayout-v4", "model": "omnidoc/PP-DocLayoutV4/PP-DocLayoutV4.onnx",
    "device": "onnxruntime 1.32.0 CPUExecutionProvider", "duration_ms": 3100,
    "ocr_pages": [], "table_model": null, "warnings": []
  }
}
```

Table segments carry sanitised HTML in `html`; formula segments carry LaTeX in `latex`; links are span offsets into `text` (`start`, `end`, `uri` or `target_page`). Computed `page_count` and `title` are included for consumers and ignored on `PUT`.

## Model and stack decisions

Full research notes and rejected alternatives are in [`docs/DECISIONS.md`](docs/DECISIONS.md). Short version:

- **Layout: PP-DocLayoutV4 ONNX** (Apache-2.0 export wrapper; model subject to PaddlePaddle model terms) — 25 classes, four-point boxes and model-native reading order in one 153 MB file. No Detectron2, Hydra or PyTorch required. Its ONNX graph is strictly batch-1; the backend processes pages one at a time and repairs obvious vertical reading-order inversions.
- **PDF plumbing: pdfplumber + pypdf + pypdfium2** (MIT/BSD/Apache-2.0) — real word boxes, grid tables, link annotations, outline, rendering. Avoids PyMuPDF's AGPL license.
- **OCR: RapidOCR 3.10 + PP-OCRv5 ONNX** (Apache-2.0) — pip-installable, CPU/GPU, explicit ISO→route mapping (`fr/de/es/… → latin`, `ko → korean`, `ja → japan`, `ru → cyrillic`, `zh-TW → chinese_cht`). No Tesseract codes sent to the wrong engine.
- **Formulas: optional RapidLaTeXOCR ONNX** — keeps default install lean; only downloads when a formula region is recognised after `--extra formula`.
- **Tables: pdfplumber + optional RapidTable SLANet-Plus ONNX** — ruled digital tables use fast pdfplumber grids (empty border rows/columns removed, false positives from aligned text rejected). The optional `tables` extra adds a checksum-pinned ~8 MB SLANet-Plus ONNX model that reconstructs scanned/borderless table regions into HTML using the same language-routed OCR parameters; `auto` runs it only when geometry fails or OCR was used, `always` forces it, and `never` stays geometry-only. Warm CPU inference is ~0.35–0.44 s/table crop; model failures warn and preserve existing table text/HTML.
- **AI: pluggable HTTP providers** — Ollama (default, local), OpenAI, OpenRouter, OpenCode, Anthropic/Claude and any OpenAI-compatible endpoint. No SDK dependency; server-side provider/API-key configuration. Retrieval stays local and lexical (BM25-style over structured segments, no vector database). When the provider is unavailable, `/info` says so and AI endpoints return `503 ai_unavailable`.
- **Frontend: Svelte 5 + Vite + pdf.js** — no component framework; built assets committed so `uv sync && uv run paperstruct serve` is enough.

## Benchmarks

Two benchmarks are included: a CPU regression harness on the project's fixture PDFs, and a reproducible multi-model layout comparison on a public subset. See [`benchmarks/layout_compare/README.md`](benchmarks/layout_compare/README.md) for full methodology, per-class AP and exact reproduction commands.

### Regression harness on fixture PDFs (CPU)

`benchmarks/evaluate.py` + `benchmarks/golden/cases.json` check required/forbidden segment types, region recall (type + IoU ≥ 0.5 + text substring), text retention versus the PDF text layer, reading-order term sequence, table cell F1, formula LaTeX presence, Markdown assertions, latency and peak RSS.

```bash
uv run python benchmarks/evaluate.py --layout pp-doclayout-v4 --json benchmarks/results/pp-doclayout-v4.json
uv run python benchmarks/evaluate.py --layout heuristic --json benchmarks/results/heuristic.json
```

Measured on 2026-12-22 on **CPU only** (x86-64, 28 logical cores, ONNX Runtime 1.32 CPU build, 8 intra-op threads, formula extra installed, 8 cases / 15 pages including an OCR case):

| Metric | PP-DocLayoutV4 (CPU, default) | Heuristic offline fallback (CPU) |
|---|---:|---:|
| Golden cases passed | **8 / 8** | 3 / 8 |
| Aggregate pipeline time (CPU) | 30.0 s · **1.99 s/page** | 1.4 s · **79 ms/page** |
| Peak RSS (CPU, whole benchmark process) | ~1.40 GB (layout + OCR + formula models) | ~0.71 GB |
| Mean text retention | **1.000** | 1.000 |
| Reading-order term accuracy | **1.000** | 1.000 |
| Golden region recall (10 regions, 4 fixtures) | **1.000** | 0.300 |
| Markdown checks | **24 / 24** | 19 / 23 |
| Table cell F1 (`table.pdf`) | **1.000** | 1.000 |

These are CPU-only regression numbers; they are not GPU latency or DocLayNet mAP claims. The heuristic backend is an explicitly selected offline/no-download mode, not a silent quality downgrade. The timed runs reused cached weights, so first-run downloads are not included.

### Multi-model layout benchmark (CPU + GPU)

[`benchmarks/layout_compare`](benchmarks/layout_compare/README.md) runs PP-DocLayoutV4, Docling Layout Heron and DocLayout-YOLO on the same 50-page pinned OmniDocBench subset (1,672 ground-truth boxes; a stratified stress subset, not a random sample) in a merged 9-class DocLayNet-style taxonomy. Measured on an **RTX 4070 Ti SUPER 16 GB** (driver 620.85.02, PyTorch 2.16.0+cu132, ONNX Runtime 1.32.0) and the same machine's CPU; warm sessions with 2 warmup pages, single-page inference, model calls timed including preprocessing/postprocessing but excluding PNG decode:

| Model | Device | mAP@0.5 (9 classes) | Median ms/page | Mean ms/page | Peak RSS | GPU memory | Weights |
|---|---|---:|---:|---:|---:|---:|---:|
| Docling Layout Heron (RT-DETRv2) | CUDA | **0.561** | **23.6** | 37.5 | 4.03 GB | 592 MB | 172 MB |
| PP-DocLayoutV4 | CUDA | 0.530 | 52.5 | 59.8 | 3.73 GB | 754 MB | 153 MB |
| DocLayout-YOLO DocStructBench | CUDA | 0.422 | 30.9 | 41.7 | 3.56 GB | 818 MB | 41 MB |
| PP-DocLayoutV4 | CPU (8 threads) | 0.530 | 1595.6 | 1601.5 | 2.53 GB | — | 153 MB |

GPU acceleration cuts PP-DocLayoutV4 median layout latency from **1.60 s/page to 52.5 ms/page (30.4×)** on this setup. On the seven classes all three models predict, mAP is close (Docling 0.545, PP-DocLayoutV4 0.541, DocLayout-YOLO 0.543); DocLayout-YOLO's DocStructBench checkpoint has no page header/footer classes. This benchmark scores **layout detection only** — reading order, table structure, formula LaTeX, OCR and Markdown quality are covered by the fixture harness above. Results are indicative (small stratified subset; possible OmniDocBench training overlap for some models); full per-class AP and caveats are in [`benchmarks/layout_compare/README.md`](benchmarks/layout_compare/README.md).

## Configuration

Environment variables use the `PAPERSTRUCT_` prefix (or a local `.env`). Copy
[`.env.example`](.env.example) to `.env` in the directory where you run
`uv run paperstruct ...`, and uncomment the settings you need:

| Variable | Default | Notes |
|---|---|---|
| `PAPERSTRUCT_DATA_DIR` | `~/.local/share/paperstruct` | SQLite DB, uploaded PDFs, job artifacts, temp dirs |
| `PAPERSTRUCT_CACHE_DIR` | `~/.cache/paperstruct` | Layout/formula model cache and OCR models |
| `PAPERSTRUCT_DEVICE` | `auto` | `auto` uses CUDA when ONNX Runtime exposes it; or `cpu` / `cuda` |
| `PAPERSTRUCT_ONNX_THREADS` | auto (≤8) | Intra-op threads for layout inference; `0` = auto |
| `PAPERSTRUCT_LAYOUT_DPI` | `150` | Page render resolution for layout detection |
| `PAPERSTRUCT_OCR_DPI` | `200` | Page render resolution for OCR |
| `PAPERSTRUCT_PAGE_BATCH_SIZE` | `4` | Pages rendered per batch (layout inference itself is batch-1) |
| `PAPERSTRUCT_LAYOUT_CONFIDENCE` | `0.5` | Detection score threshold |
| `PAPERSTRUCT_MAX_UPLOAD_MB` | unlimited | Optional upload size cap for hosted use; rejected with `413 file_too_large` |
| `PAPERSTRUCT_MAX_PAGES` | unlimited | Optional page-count cap for hosted use; rejected with `422 too_many_pages` |
| `PAPERSTRUCT_SYNC_PAGE_LIMIT` | `12` | Above this, analyze automatically returns a `202` job |
| `PAPERSTRUCT_AI_PROVIDER` | `ollama` | `ollama`, `openai`, `openrouter`, `opencode`, `openai_compatible` or `anthropic` |
| `PAPERSTRUCT_AI_MODEL` | empty (first available) | Default model for the active provider; the UI can select another listed model |
| `PAPERSTRUCT_AI_API_KEY` | empty | Server-side API key for hosted providers; never returned by `/info` or logs |
| `PAPERSTRUCT_AI_BASE_URL` | provider preset | Override base URL (required for `openai_compatible`) |
| `PAPERSTRUCT_AI_MODELS_URL` | provider preset | Override model-list endpoint when a gateway uses a different path |
| `PAPERSTRUCT_AI_TIMEOUT` | `180` | Read timeout in seconds for the active AI provider |
| `PAPERSTRUCT_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama base URL (Compose uses `http://ollama:11434`; `AI_BASE_URL` overrides) |
| `PAPERSTRUCT_OLLAMA_MODEL` | empty (auto first model) | Legacy Ollama default model; `AI_MODEL` overrides |
| `PAPERSTRUCT_OLLAMA_TIMEOUT` | `180` | Legacy Ollama timeout when `AI_TIMEOUT` is unset |
| `PAPERSTRUCT_LOG_LEVEL` | `INFO` | `serve --log-level` overrides |
| `PAPERSTRUCT_WEB_DIST` | bundled `web/dist` | Override static UI directory |

Limits are also reported by `GET /api/v1/info`.

## Development

```bash
uv sync
uv run ruff check src tests benchmarks
uv run pyright
uv run pytest                       # fast unit + API tests (95)
uv run pytest -m slow               # model, OCR and neural API integration tests (11)
uv run python benchmarks/evaluate.py --layout pp-doclayout-v4

cd frontend
npm install
npm run check
npm run build                       # writes src/paperstruct/web/dist
npm run dev                         # Vite dev server on :5173, proxies /api to :8763
```

Slow tests require the layout model cache (or network access on the first run). Fixtures under `tests/fixtures/` come from the public HURIDOCS `pdf-document-layout-analysis` test set; they are small sample PDFs used only for regression tests.

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md), [`SECURITY.md`](SECURITY.md) and [`CHANGELOG.md`](CHANGELOG.md). Citation metadata is in [`CITATION.cff`](CITATION.cff).

### CI and releases

`.github/workflows/ci.yml` runs lint/types, fast tests on Python 3.11 and 3.12, slow model/OCR integration tests, frontend check + build consistency, wheel/sdist build plus clean-install verification, and Docker smoke tests.

`.github/workflows/release.yml` builds distributions on GitHub Releases and publishes:

- **PyPI** via trusted publishing (configure the `pypi` environment and a trusted publisher for this repository on PyPI)
- **GHCR** automatically using the repository token (`ghcr.io/<owner>/paperstruct`)
- **Docker Hub** (`docker.io/<user>/paperstruct`) when repository secrets `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` are configured

Release steps:

1. Update the version in `pyproject.toml` and `src/paperstruct/__init__.py`.
2. Rebuild the UI if needed and run the checks above.
3. Commit, tag with `vX.Y.Z`, and create a GitHub Release for that tag.

Local packaging check:

```bash
uv build
uv venv /tmp/paperstruct-wheel
uv pip install --python /tmp/paperstruct-wheel/bin/python dist/*.whl
/tmp/paperstruct-wheel/bin/paperstruct version
```

## Honest limits

- **Layout is one page at a time.** The exported PP-DocLayoutV4 graph is batch-1; rendering/OCR are batched around it. Measured layout-only latency is ~1.6 s/page on CPU and ~52 ms/page on an RTX 4070 Ti SUPER with `onnxruntime-gpu`; see Benchmarks for methodology.
- **Table structure is model-limited.** Digital tables use pdfplumber grids; with `uv sync --extra tables`, SLANet-Plus reconstructs scanned/borderless table crops into HTML with OCR. Extremely dense merged-cell, rotated or handwritten tables can still be incomplete; failures fall back to OCR text and remain editable. Without the extra, scans keep OCR text only.
- **Formula LaTeX needs the `formula` extra.** Quality is model-limited (see `formula_display` fixture); inline formula segments are recognised individually. Formula boxes with no text and no LaTeX are dropped.
- **OCR language routing is explicit.** `auto` uses the PP-OCRv5 Chinese/English/Japanese route; choose `en`, `fr`, `de`, `ko`, `ja`, `ar`, `ru`, etc. for other scans. `ocr: "always"` still prefers a good digital text layer unless OCR produces >1.2× more characters on that page. Rotated pages are rasterised at 150 DPI when building a searchable PDF.
- **Translation protects structure but simplifies tables.** Headings, paragraphs, list items, captions, footnotes and table cell text are translated; formula, code, images and table markup stay intact. Link spans are cleared on translated segments because offsets change. Completed translations are saved separately per document (SQLite) and can be reopened/exported/deleted from the workspace Translations library; they are snapshots and are not written back over the canonical document or automatically refreshed after edits/re-analysis. Completed batches are cached in SQLite (`translation_cache`) by provider/model/target language/source text so retries and restarts avoid repeating model work; cached translations are not evicted automatically.
- **Chat retrieval is lexical and selective.** The assistant does not send the whole PDF to the model: it sends the top 5 retrieved segment chunks with citations (BM25-style scoring over English + CJK tokens, no embeddings). Retrieval includes page one and deduplicated page headers/footers (so dates and document symbols are visible), expands date questions, honours explicit page references and uses the previous user question on follow-ups. It is still not a substitute for a full semantic RAG stack, and the model can miss facts in unselected chunks; the assistant refuses when the model/endpoint is unavailable.
- **Hosted AI sends retrieved document context to that provider.** Ollama is the local-first default; OpenAI/OpenRouter/OpenCode/Anthropic/custom endpoints are explicit opt-in through server environment variables. API keys stay server-side.
- **Single worker per process.** Jobs are persistent in SQLite and recovered after restart, but there is no distributed queue. Run one API process per data directory.
- **No Office/EPUB input**, no OCR for vertical-script legacy models beyond PP-OCR routes, no digitisation of handwritten math.
- **Page furniture** (`page_header`/`page_footer`) is kept in JSON but omitted from Markdown/HTML by default; JSON always contains every segment.

## License

Apache-2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for third-party software and model attributions. PP-DocLayoutV4 and SLANet-Plus are PaddlePaddle-team models; their ONNX files are redistributed subject to the corresponding model terms. RapidOCR, PP-OCR, RapidTable, RapidLaTeXOCR, pdfplumber, pypdf, pypdfium2, reportlab, Svelte, Vite and pdf.js retain their own licenses.
