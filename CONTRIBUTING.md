# Contributing to Paperstruct

Thanks for wanting to help! Bug reports, real-world failing PDFs, benchmark cases and concise improvements are welcome.

## Development setup

Requirements: Python 3.11/3.12, `uv`, and Node 24 for UI changes.

```bash
uv sync --extra formula --extra tables
cd frontend && npm ci && cd ..
```

Run the checks before opening a PR:

```bash
uv run ruff check src tests benchmarks
uv run pyright
uv run pytest
uv run pytest -m slow           # downloads models on first run
cd frontend && npm run check && npm run build
```

## Guidelines

- Keep the core deterministic and local-first; optional models and AI providers must degrade cleanly.
- Do not load models at import time or use fixed global paths. Per-request state belongs in objects or request-local storage.
- Reuse existing schema, geometry, storage and conversion helpers instead of duplicating logic.
- Add tests for behavior and edge cases, not implementation details. Keep new fixtures small and license-compatible; do not commit model weights or generated caches.
- If you change the frontend, commit the rebuilt `src/paperstruct/web/dist` bundle and verify the main workspace flow in a browser.
- Update README/docs when user-visible behavior changes.

## Reporting issues

Include the Paperstruct version, OS/Python, whether OCR/tables/formulas were enabled, whether a model was cached, and a minimal PDF if possible. Sensitive documents can be reduced or described instead of attached.
