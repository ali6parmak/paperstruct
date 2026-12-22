# Paperstruct — technical decisions

Date: 2026-12-22. Scope: layout, reading order, OCR, tables, formulas, conversion,
AI integration, API, and UI. Numbers marked **measured** come from this
repository's `benchmarks/evaluate.py` and fixtures on the development machine
(28 logical cores, NVIDIA RTX 4070 Ti SUPER present but CPU ONNX Runtime build);
third-party numbers are labelled as such and were not trusted blindly.

## Summary

| Area | Decision | Why |
|---|---|---|
| License | Apache-2.0 | Permissive, compatible with the chosen runtime stack and models. |
| Package manager | `uv` + `pyproject.toml` only | One dependency source, reproducible lock, fast Python 3.12 environment. |
| Layout | **PP-DocLayoutV4 ONNX** (`omnidoc/PP-DocLayoutV4`, 153 MB) via ONNX Runtime | 25 layout classes, 4-point boxes, **model-native reading order**, permissive code. No Detectron2/PyTorch dependency. |
| Offline fallback | Built-in `heuristic` backend sharing the same postprocessing | Works without downloads for digital PDFs; makes tests fast; not a second hidden pipeline. |
| Word extraction | `pdfplumber` (MIT) with real word boxes/styles and `x_tolerance=1.5`, plus `pypdf` (BSD) for outline/links/metadata | Avoids PyMuPDF's AGPL license; real per-word coordinates instead of approximated grids. |
| Rasterisation | `pypdfium2` (Apache-2.0/BSD-3) | Fast PDFium rendering with no AGPL dependency; used for layout input, OCR, formulas and image crops. |
| OCR | **RapidOCR 3.10** (PP-OCRv5 ONNX routing) | Pure ONNX, CPU/GPU, Chinese/English/Japanese in one default route; explicit ISO→PP-OCR mapping avoids the old Tesseract-code mismatch. Searchable PDF via invisible text overlay. |
| Tables | `pdfplumber.find_tables()` (digital grids) + optional extra: **RapidTable SLANet-Plus** ONNX (~8 MB) | Zero extra model for digital tables; optional model reconstructs scanned/borderless tables in auto fallback or always mode, with OCR text preserved if unavailable. |
| Formulas | Optional extra: **RapidLaTeXOCR** ONNX (171 MB cached, checksum pinned) | Keeps the default install small; LaTeX works on formula regions when enabled. |
| Translation & assistant | Pluggable HTTP providers: Ollama (default), OpenAI, OpenRouter, OpenCode, Anthropic/Claude and generic OpenAI-compatible; `httpx` only, no SDKs | Local-first default, hosted providers explicitly configured server-side; degrades cleanly with 503 when the provider is unavailable. Keys never leave the server. |
| Retrieval | In-process lexical BM25-style scoring over structured segment chunks | No vector DB or embedding model required; deterministic and fast; citations map to page + segment ids. |
| Persistence | SQLite (stdlib `sqlite3`, WAL) + filesystem per-document directories | Pipeline supports documents with zero shared mutable request state; in-process worker thread with persistent job queue. |
| API | FastAPI `/api/v1`, canonical JSON schema `1.0`, job resources, SSE chat stream | One predictable shape, explicit error envelope, progress for long work. |
| Frontend | Svelte 5 + Vite + TypeScript + `pdfjs-dist` | Small dependency footprint, direct canvas overlay, real editing, custom polish without a UI kit. |

## Layout model research

Current (late 2026) options evaluated:

- **PP-DocLayoutV4 ONNX** (`omnidoc/PP-DocLayoutV4`, ONNX export of Paddle's official V4 inference graph):
  25 classes, four-point boxes, relation/successor logits for reading order.
  Third-party OmniDocStructBench (Nov 2026) reports 85.0% translation-ready pages
  on OmniDocBench and 82.1% on DocLayNet, with 90.4% pages fully in reading order;
  PP-DocLayoutV2 (MinerU) is strongest on translation-ready (86.6% OmniDoc) but
  the ONNX path for V4 is a single self-contained 153 MB file with ordering built in.
  Chosen as default.
- **Docling Heron / Heron-101** (RT-DETR v2, Apache-2.0, 171/307 MB):
  strong DocLayNet mAP (third-party 68.9 mAP) and clean ONNX export, but no
  reading-order output and weaker OmniDocBench translation-ready score (66.9%).
  Would require a separate PyTorch stack for the better Heron-101 checkpoint.
  Kept as an alternative, not shipped as a second default.
- **DocLayout-YOLO**: compact and fast, popular, but lower third-party
  translation-ready score (73–75%) and no reading order; not needed.
- **Surya layout**: strong DocLayNet score, 0.16.7 needs a heavier runtime and
  has lower OmniDocBench translation readiness; not chosen.
- **MinerU / PP-DocLayoutV2**: excellent accuracy, but the surrounding MinerU
  installation is large and tightly coupled; the ONNX V2/V4 port gives most of
  the benefit without its dependency tree.
- **LayoutLMv3 / VGT (old project)**: needs Detectron2, heavy weights, slow CPU,
  file-based inference loop; explicitly rejected.

### PP-DocLayoutV4 integration notes

- The shipped ONNX graph is **batch-1** despite dynamic-looking input shapes
  (internal reshapes are fixed to batch 1); the backend feeds one page at a time
  and pipelines rendering/OCR in small batches. This was found by testing, not
  assumed from the export metadata.
- Input is 800×800 RGB (`/255`, NCHW); page render DPI is 150 for layout, 200
  when OCR/formulas are active. Coordinates are mapped back to PDF points.
- Reading-order decoding (relation + successor logits, cycle removal, NMS,
  page-sized image drop) is adapted from `omnidocai/PP-DocLayoutV4-ONNX`
  (Apache-2.0), with attribution in `NOTICE`.
- A small post-pass repairs obvious vertical order inversions (same-column
  stacked blocks). The model's reading-order logits are not deterministic enough
  on near-ties for heading-like stacks; the post-pass fixed a real observed
  inversion on `toc-test.pdf`.
- Model weights are downloaded lazily to `~/.cache/paperstruct/models` (or
  `PAPERSTRUCT_CACHE_DIR`), SHA-256 verified, never committed.

### Measured layout performance (this repo)

Environment: x86-64, 28 logical cores, NVIDIA RTX 4070 Ti SUPER 16 GB (driver
620.85.02, CUDA 13.5), ONNX Runtime 1.32.0 (CUDA and CPU builds), PyTorch
2.16.0+cu132, warm sessions. Layout benchmarks use the 50-page pinned
OmniDocBench subset described in `benchmarks/layout_compare/README.md`; the
fixture harness includes the full OCR/formula pipeline.

| Measurement | Result |
|---|---|
| PP-DocLayoutV4 layout-only, CUDA, 50 pages | **52.5 ms/page** median, 59.8 ms/page mean, 98.4 ms p95 (weight cache 153 MB) |
| PP-DocLayoutV4 layout-only, CPU (8 threads), 50 pages | **1595.6 ms/page** median, 1601.5 ms/page mean, 1639.0 ms p95 |
| GPU speedup for PP-DocLayoutV4 layout inference | **30.4×** median, **26.8×** mean |
| Docling Layout Heron layout-only, CUDA, same 50 pages | **23.6 ms/page** median, 37.5 ms/page mean; mAP@0.5 0.561 |
| DocLayout-YOLO DocStructBench layout-only, CUDA, same 50 pages | **30.9 ms/page** median, 41.7 ms/page mean; mAP@0.5 0.422 (7/9 classes) |
| PP-DocLayoutV4 layout-only, CUDA, same 50 pages | mAP@0.5 **0.530** (9/9 classes) |
| PP-DocLayoutV4 fixture pipeline, 15 fixture pages, CPU | **1.99 s/page** aggregate, 30.0 s wall for 8 cases |
| Heuristic backend, 15 fixture pages, CPU | **79 ms/page** total pipeline |
| Peak process RSS, fixture benchmark (layout + OCR + formula models, CPU) | **~1.40 GB** |

GPU path: `CUDAExecutionProvider` is selected automatically when
`onnxruntime-gpu` is installed (`PAPERSTRUCT_DEVICE=auto`), and
`paperstruct doctor` reports it. The GPU measurement used
`onnxruntime-gpu[cudnn] 1.32.0`; in this CUDA 13 environment the pip cuDNN wheel
needs its `libcudnn.so.9` exposed via a `libcudnn.so` symlink on
`LD_LIBRARY_PATH` (documented in `benchmarks/layout_compare/README.md`). On a
system CUDA/cuDNN install no workaround is needed. Do not install CPU and GPU
ONNX Runtime wheels in the same environment (swap, don't add). Peak GPU memory
(NVML per-process peak including runtime overhead) was 754 MB for PP-DocLayoutV4,
592 MB for Docling Heron and 818 MB for DocLayout-YOLO.

Multi-model result interpretation: on the small stratified OmniDocBench subset,
Docling Heron has the highest overall 9-class mAP (0.561) and lowest GPU latency
(23.6 ms median), PP-DocLayoutV4 is close (0.530 mAP, 52.5 ms median) and leads
on text, table and footnote AP, while DocLayout-YOLO is the smallest checkpoint
(41 MB) with competitive mAP on the seven classes its checkpoint predicts. On
the seven shared classes all three are nearly tied (~0.541–0.545 mAP). This is
layout detection only, not a reading-order/OCR/table-structure ranking; the
full per-class table and caveats are in `benchmarks/layout_compare/README.md`.
Possible OmniDocBench training overlap for some models means this is an
indicative comparison, not a held-out generalization claim.

## AI provider design

- One narrow `AIProvider` interface in `src/paperstruct/providers.py`: status/readiness,
  model listing/resolution, sync chat and async streaming chat. Retrieval, prompts,
  citation construction, translation batching and review caching stay provider-agnostic.
- Presets: `ollama` (native local API), `openai` (`api.openai.com/v1`),
  `openrouter` (`openrouter.ai/api/v1`), `opencode`
  (`opencode.ai/inference/openai/v1`, model list at `/inference/v1/models`),
  `openai_compatible` (custom base URL, optional key) and `anthropic` (Messages API,
  `x-api-key`, `anthropic-version: 2023-06-01`, system prompt separated, SSE
  `content_block_delta` streaming). OpenCode's GPT/Claude Responses/Anthropic routes are
  not routed automatically; the preset targets its Chat Completions family.
- Configuration is server-side: `PAPERSTRUCT_AI_PROVIDER`, `AI_MODEL`, `AI_BASE_URL`,
  `AI_MODELS_URL`, `AI_API_KEY`, `AI_TIMEOUT`; legacy Ollama variables still work.
  The API key is a `SecretStr` and is never returned by `/api/v1/info` or logged.
  `/info` returns a generic `ai` status with provider, remote flag, URL, models,
  default model, readiness and actionable error. The browser cannot supply arbitrary
  base URLs or credentials (SSRF/key-leak protection).
- Remote providers are clear opt-in and explicitly labelled in the UI; retrieved
  document context is sent only to the configured provider. Review cache keys include
  provider id, model and document hash so different providers cannot collide.
- OpenAI-compatible uses `/models`, `/chat/completions` and SSE `data:` chunks;
  Anthropic uses `/models`, `/messages` and Anthropic SSE events. JSON-producing prompts
  rely on explicit prompt instructions and existing JSON parsing/retry because not all
  providers accept OpenAI `response_format`. Errors map to the existing envelope
  (`ai_unavailable`, `ai_timeout`, `model_not_found`, `ai_model_error`, `ai_rate_limited`).

## OCR research and decision

- **RapidOCR 3.10** (PP-OCRv5 ONNX): pip-installable, CPU by default, explicit
  `lang_type` routing. Chosen. `Global.model_root_dir` points at the user cache
  (`<cache>/models/rapidocr`), so model files download lazily to a writable
  cache instead of the installed package under read-only deployments (Docker).
- Tesseract/ocrmypdf: requires system Tesseract + language packs; language code
  handling was the source of the old project's bug. Rejected as the default,
  though Tesseract can be added externally if needed.
- PaddleOCR / Surya OCR / EasyOCR: heavier dependency stacks (PaddlePaddle or
  PyTorch) for no clear quality gain on the target fixtures.

Language handling: ISO codes and aliases map explicitly to PP-OCR routes
(`fr/de/es/... -> latin`, `ko -> korean`, `ja -> japan`, `ru -> cyrillic`,
`zh-TW -> chinese_cht` with PP-OCRv4, `auto -> ch` PP-OCRv5). Unsupported codes
fail with a 400-style validation error instead of silently sending the wrong
code. Tested on English and French scan fixtures; Korean/Chinese fixtures are
in the suite for model/non-OCR checks and can be OCR'd with explicit language.

Searchable PDFs are produced by merging an invisible text layer (ReportLab,
render mode 3) onto the original pages, preserving vector content; rotated pages
are rasterised and rebuilt in visual orientation. Hidden text uses CID fonts for
CJK and Helvetica for Latin.

## Tables and formulas

- Digital tables: `pdfplumber` grid detection, cleaned (empty border rows/cols
  dropped, first row as `<thead>`), HTML-escaped, sanitised again at conversion
  time. False-positive tables from aligned text are rejected by requiring at
  least two rows with ≥2 populated cells. `table.pdf` round-trips the cell grid
  exactly; `test.pdf` produces no false table.
- Optional table structure model (`[tables]` extra, RapidTable 3.0.2,
  Apache-2.0 code): listens on layout-detected table regions and reconstructs
  HTML using SLANet-Plus ONNX (`slanet-plus.onnx`, 7.8 MB, SHA-256 pinned
  `d57a942a…`), downloaded lazily to `~/.cache/paperstruct/models/rapid-table`
  rather than the package directory. RapidTable's internal RapidOCR is given
  Paperstruct's language-routed OCR params so the same explicit ISO mapping is
  preserved. Table crops are tight (padding hurt accuracy in testing), rendered
  at ≥200 DPI when layout rendered at 150, and normalized by dropping empty
  rows, promoting the first populated row to `<thead><th>`, preserving sanitized
  `colspan`/`rowspan`, and extracting searchable TSV-like text into
  `Segment.text`.
- Table model modes: `auto` (default) runs only when the page used OCR or a
  table region has no digital HTML; `always` runs on every detected table
  region; `never` stays geometry/OCR-text only. Missing extra, download errors,
  initialization failures and inference failures degrade with warnings and keep
  existing text/HTML. Successful use records `analysis.table_model =
  "slanet-plus"` and marks the table text source as OCR. The warning “no
  detected table grid” is removed for tables the model resolves.
- Measured on table fixtures (CPU ONNX Runtime, 28 logical cores, warm engine):
  table crop recognition **0.35–0.44 s** per table; `table.pdf` crop returns the
  exact expected grid; a rendered scanned copy of `table.pdf` analyzed through
  PP-DocLayoutV4 + OCR + auto table model produces the structured table HTML
  (`Column 1/2`, `Data 1A/1B`, `Data 2A/2B`) in ~3.8 s total. This is a
  regression fixture measurement, not a broad table benchmark.
- Limits: no table foundation model for arbitrary merged/rotated/handwritten
  tables; model output is sanitized and editable in the UI. Without the extra,
  scans keep OCR text and remain editable. The extra also declares
  `opencv-python`; the uv `exclude-dependencies` rule prevents it from
  overwriting the headless OpenCV used by RapidOCR, and both extras can be
  installed together.
- Formulas: optional `[formula]` extra. Why optional: RapidLaTeXOCR pulls ~171 MB
  of ONNX models plus tokenizers/OpenCV; default install stays lighter. It is
  lazy-loaded, cached in the user cache, checksum verified, and recognition
  failure never fails the document (the formula region keeps its text).
  `formula.pdf` produces a LaTeX string with the extra installed. Note the
  extra pins `tokenizers<1` because tokenizers 1.0 removed the `.decode` API
  it calls. `rapid-latex-ocr` also declares `opencv-python` while RapidOCR uses
  `opencv-python-headless`; `[tool.uv] exclude-dependencies = ["opencv-python"]`
  prevents the two distributions from overwriting the shared `cv2` package.
  Verified that base sync, formula-extra sync and removing the extra all keep
  `cv2` importable.
- Model weights/licenses: RapidLaTeXOCR is Apache-2.0; PP-OCR models are
  Apache-2.0. PP-DocLayoutV4's ONNX model is redistributed by OmniDoc and
  subject to the PaddlePaddle model terms; its code/export wrapper is
  Apache-2.0. See `NOTICE`.

## PDF stack licensing

The old service used PyMuPDF, which is AGPL-3.0/commercial. Paperstruct keeps
the core install permissive: `pdfplumber` + `pdfminer.six` (MIT), `pypdf` (BSD),
`pypdfium2` (Apache-2.0/BSD-3), `reportlab` (BSD). The optional formula and
table packages declare `opencv-python`; it is excluded in favour of
`opencv-python-headless`, which is already required by RapidOCR and provides
the same `cv2` module without conflicting wheel files.

## Conversion design

- Canonical schema (`src/paperstruct/schema.py`): coordinates in PDF points,
  top-left visual origin, clearly documented; segments carry type, bbox, text,
  table HTML, formula LaTeX, reading order, confidence, source/raw label, text
  source (`pdf`/`ocr`), optional heading level and link spans.
- Word-to-segment assignment happens once in `postprocess.build_page`; orphan
  words become text blocks so no source text is silently dropped. Model-native
  order is used when present; the heuristic backend uses recursive XY-cut.
- Reading order and text extraction are pure functions; converters consume a
  stored `Document` without re-analysing. API `PUT /documents/{id}` accepts an
  edited canonical document; UI edits flow through it.
- Markdown/HTML: headings with hierarchy, lists, clean paragraphs (line-wrap
  joining, CJK spacing, dehyphenation), tables as sanitised HTML, formulas as
  `$$...$$`/HTML, external/internal links as anchors, captions/figures with
  `_pictures/` crops, optional generated TOC or PDF outline TOC, optional page
  furniture. ZIP bundles `.md`, `.html`, `.json` and images deterministically.
- All conversion HTML is escaped; table HTML passes an allowlist sanitiser;
  URLs are restricted to http/https/mailto/tel/anchors.

## Evaluation harness

`benchmarks/evaluate.py` + `benchmarks/golden/cases.json` check real fixtures:
required/forbidden segment types, title content, golden region recall
(type + IoU ≥ 0.5 + text substring), in-order term search, text retention
(alphanumeric character ratio vs the PDF text layer), table cell F1, formula
LaTeX presence, Markdown assertions, latency and peak RSS. Small fixture set by
design; it is a regression/smoke benchmark, not a claim of DocLayNet mAP.

- Latest fixture run (CPU, 2026-12-22, `benchmarks/results/pp-doclayout-v4.json`):

- 8/8 cases passed; 15 pages; 30.0 s wall; **1.99 s/page** aggregate; 1.40 GB peak RSS.
- Golden region recall 1.00 (10/10 regions across 4 PDFs), text retention 1.00,
  reading-order term accuracy 1.00, Markdown checks 24/24, table cell F1 1.00,
  formula LaTeX present, OCR case passed.
- Heuristic fallback (`benchmarks/results/heuristic.json`): 3/8 golden cases
  passed, 0.30 region recall, 19/23 Markdown checks, 79 ms/page — expectedly
  weaker on heading/table/formula structure, confirming why the neural default
  exists while retaining a fast offline option.
- Multi-model layout comparison (`benchmarks/layout_compare/`): 50 pinned
  OmniDocBench pages, 1,672 GT boxes, 9-class merged DocLayNet-style taxonomy,
  class-aware mAP@0.5 plus per-page latency. Results: Docling Heron 0.561 mAP /
  23.6 ms median GPU; PP-DocLayoutV4 0.530 mAP / 52.5 ms GPU / 1595.6 ms CPU;
  DocLayout-YOLO DocStructBench 0.422 mAP (7/9 classes) / 30.9 ms GPU. Full
  methodology, per-class AP, revisions and reproduction commands in
  `benchmarks/layout_compare/README.md`. This is layout detection only and the
  subset is stratified; see caveats there.

## UX and API decisions

- API always returns one canonical Document shape; analyze is synchronous for
  small documents and returns a persistent 202 Job for explicit async requests
  or documents above the configured sync page limit (default 12). Jobs expose
  status, progress, stage, result, and optional artifact; the UI polls.
  `AnalyzeOptions` includes `table_model` (`auto|always|never`); `/info` reports
  `capabilities.table_model` and whether the model is cached.
- All long work runs through one SQLite-backed in-process worker (no Redis
  requirement); one connection per operation, WAL, lazy thread-safe model
  registry, per-request temp directories cleaned in `finally`.
- Errors are `{error:{code,message,detail}, request_id}` with request ids echoed
  in `X-Request-ID`; 4xx for bad/encrypted/oversized PDFs, 503 with actionable
  messages when the configured AI provider or a model is unavailable.
- UI: Svelte SPA, PDF.js canvas + SVG/HTML overlay, edit mode (move/resize/draw/
  delete/relabel/reading order), list/text inspector, live HTML preview,
  export menu, options popover (including table structure mode), library,
  OCR/translation controls, streaming document chat with clickable citations
  and an opt-in AI review. One origin serves API + built UI; no Gradio.
- AI is optional and local-first by default: the active provider (Ollama or a
  configured hosted provider) is reported by `/info`; when unavailable, UI clearly
  disables chat/translation and shows the provider error. AI review caches suggestions
  keyed by provider + document content + model; the deterministic document stays
  canonical.

## MCP integration decision

- Chosen: a local **stdio** MCP server (`paperstruct mcp`) built with the official MCP Python SDK and a thin adapter over the existing library/storage.
- Expose five compact tools: `analyze_pdf`, `list_documents`, `get_document_summary`, `search_document`, `export_document`. Tools return summaries, citations and file paths rather than dumping complete canonical JSON into model context.
- No network listener, no API key, no shell and no destructive edit/delete tools in v1. Stdout is strictly JSON-RPC; logs go to stderr. The same SQLite data directory means MCP-analyzed documents appear in the web library.
- Packages the SDK in base dependencies (small relative to model/PDF stack) so `uv run paperstruct mcp` works without a second extra. Rejected: requiring `paperstruct serve` and proxying REST (extra port/lifecycle), GRadio plugins, or per-client custom integrations.

## Translation persistence and resume

- Completed translations remain first-class saved snapshots in SQLite (`translations`), independent of the canonical document.
- For long/paid provider runs, completed provider batches are cached in `translation_cache` keyed by a SHA-256 of provider identity (id + base URL), model, target language and source text. Each successful batch commits immediately; a restart or retry sends only uncached blocks. Cache entries are content-addressed and reusable across documents, with no automatic eviction yet.
- Saved translations can be deleted individually (`DELETE /api/v1/documents/{id}/translations/{translation_id}`) without touching the document or source PDF.
- Opening a workspace polls active `translate` jobs for that document and follows them through transient server restarts; a topbar status pill shows progress and the saved translation modal opens when the job succeeds. Other job kinds still use the existing polling flow.

## Release and CI

- CI runs lint/types, fast tests on Python 3.11/3.12, slow model/OCR integration tests, frontend check/build consistency, wheel/sdist clean-install verification and a Docker smoke test.
- Release workflow publishes PyPI via trusted publishing, GHCR via `GITHUB_TOKEN`, and Docker Hub when `DOCKERHUB_USERNAME`/`DOCKERHUB_TOKEN` secrets are present. Optional GPU extra is installed separately rather than through `uv sync --all-extras`.

## Rejected alternatives / deliberate limits

- No Detectron2, no Hydra, no global model at import, no fixed per-request
  filesystem paths, no dual unrelated `fast` pipelines, no Uwazi endpoints.
- No vector database/embeddings in v1; lexical retrieval over structured
  segments suffices and keeps install small. Easy to swap later behind the same
  `answer_question`/retrieval functions.
- No heavy table foundation model; SLANet-Plus is an optional ONNX structure
  recognizer for table crops, with digital pdfplumber grids remaining the fast
  default and OCR text fallback when unavailable.
- PP-DocLayoutV4 graph runs batch 1; do not re-enable `page_batch_size` as model
  batching without re-validating the ONNX graph.
