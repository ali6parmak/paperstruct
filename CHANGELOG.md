# Changelog

All notable changes to Paperstruct are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions use
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Reproducible multi-model layout benchmark on a pinned 50-page OmniDocBench subset with shared taxonomy, class-aware mAP@0.5, per-page latency, peak RSS and GPU memory reporting.
- CUDA benchmark path for Paperstruct and comparison adapters for Docling Layout Heron and DocLayout-YOLO DocStructBench with pinned model revisions.

### Fixed

- MCP tools now advertise explicit `readOnlyHint`, `destructiveHint`, `idempotentHint` and `openWorldHint` annotations so hosts can warn users before mutating actions.
- Benchmark documentation now explicitly labels CPU-only regression timings and measured CUDA latency; previously reported ~1.7-2.0 s/page was ambiguous CPU-only data.

## [0.1.0] - 2026-12-22

### Added

- Canonical versioned (`schema_version: "1.0"`) document model with page coordinates in PDF points, reading order, segment provenance, table HTML, formula LaTeX, heading levels and link spans.
- PP-DocLayoutV4 ONNX layout backend with model-native reading order, four-point boxes and a model-free geometry fallback (`heuristic`).
- Word-level text extraction and reflow with CJK spacing, dehyphenation, table HTML sanitisation, heading inference, page furniture handling and PDF outline extraction.
- RapidOCR (PP-OCRv5 ONNX) with explicit language routes and searchable PDF generation using invisible text layers.
- Optional RapidLaTeXOCR formula recognition (`formula` extra) and optional RapidTable SLANet-Plus table structure recognition (`tables` extra) with lazy downloads and checksum verification.
- Deterministic Markdown, standalone HTML, JSON and zip conversions with `_pictures/`, tables, formulas, links, TOC and page-image assets.
- FastAPI `/api/v1` service with canonical responses, request ids, consistent errors, persistent SQLite jobs/progress and page images.
- Svelte 5 + PDF.js workspace with overlay inspection, editing (move/resize/draw/relabel/reorder/delete), previews, exports, document library and options.
- Pluggable AI providers: local Ollama, OpenAI, OpenRouter, OpenCode, Anthropic/Claude and generic OpenAI-compatible endpoints; grounded lexical retrieval with clickable citations; opt-in AI review; structure-preserving translation with saved translations.
- Translation batch cache/resume, saved-translation deletion, active job recovery polling in the workspace and translated-file export.
- Local stdio MCP server (`paperstruct mcp`) exposing analysis, summary, search and export tools to MCP clients.
- Typer CLI with rich terminal progress, `--json` outputs, model management, diagnostics and searchable-PDF OCR.
- CPU-first ONNX execution with automatic CUDA selection when `onnxruntime-gpu` is available; lazy model loading and per-instance state.
- Docker/Compose setups, CI checks, release workflow for PyPI/GHCR/Docker Hub, benchmark harness with golden fixtures and screenshot/decision documentation.

### Changed

- Default local API/UI port is now `8763` instead of `8000` (override with `--port` or the Compose port mapping).

[0.1.0]: https://github.com/ali6parmak/paperstruct/releases/tag/v0.1.0
