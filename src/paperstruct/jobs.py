"""Persistent in-process job runner and built-in job handlers."""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from paperstruct.ai import TranslationResult, translate_document
from paperstruct.config import Settings
from paperstruct.errors import AppError
from paperstruct.ocr import build_searchable_pdf, resolve_ocr_language, run_ocr_pdf
from paperstruct.pipeline import analyze_pdf
from paperstruct.providers import create_ai_provider
from paperstruct.schema import AnalyzeOptions
from paperstruct.storage import Job, Storage

logger = logging.getLogger(__name__)

HandlerResult = tuple[Any, dict[str, Any] | None]


@dataclass(slots=True)
class JobContext:
    job: Job
    storage: Storage
    settings: Settings
    progress: Callable[[float, str, str], None]


Handler = Callable[[JobContext], HandlerResult]


def _handle_analyze(ctx: JobContext) -> HandlerResult:
    document_id = ctx.job.document_id
    if not document_id:
        raise AppError("Analyze job has no document.", code="invalid_job", status_code=422)
    options = AnalyzeOptions.model_validate(ctx.job.payload.get("options", {}))
    record = ctx.storage.get_document_record(document_id)
    source = ctx.storage.source_pdf_path(document_id)
    document = analyze_pdf(
        source,
        options,
        settings=ctx.settings,
        document_id=document_id,
        filename=record.filename,
        progress=ctx.progress,
    )
    saved = ctx.storage.save_analysis(document, options=options.model_dump(mode="json"))
    for page in saved.pages:
        page.image = f"/api/v1/documents/{saved.id}/pages/{page.number}/image"
    return saved.model_dump(mode="json"), None


def _handle_ocr(ctx: JobContext) -> HandlerResult:
    document_id = ctx.job.document_id
    if not document_id:
        raise AppError("OCR job has no document.", code="invalid_job", status_code=422)
    language = str(ctx.job.payload.get("lang") or "en")
    try:
        resolve_ocr_language(language)
    except ValueError as exc:
        raise AppError(str(exc), code="invalid_language", status_code=422) from exc
    record = ctx.storage.get_document_record(document_id)
    source = ctx.storage.source_pdf_path(document_id)
    document = run_ocr_pdf(
        source,
        language,
        dpi=ctx.settings.ocr_dpi,
        threads=ctx.settings.onnx_threads or 4,
        model_root_dir=ctx.settings.model_dir / "rapidocr",
        progress=ctx.progress,
    )
    ctx.progress(92, "Writing PDF", "Adding hidden text layer")
    output = ctx.settings.jobs_dir / ctx.job.id / "ocr.pdf"
    build_searchable_pdf(source, document, output)
    stem = Path(record.filename).stem or "document"
    artifact = {
        "artifact_path": output,
        "artifact_filename": f"{stem}-ocr.pdf",
        "artifact_media_type": "application/pdf",
    }
    return document.to_dict(), artifact


def persist_translation(storage: Storage, document_id: str, result: TranslationResult) -> TranslationResult:
    summary = storage.save_translation(
        document_id,
        target_lang=result.target_lang,
        language_name=result.language_name,
        model=result.model,
        markdown=result.markdown,
        html=result.html,
        document=result.document,
    )
    return result.model_copy(
        update={"translation_id": summary.id, "created_at": summary.created_at}
    )


def _handle_translate(ctx: JobContext) -> HandlerResult:
    document_id = ctx.job.document_id
    if not document_id:
        raise AppError("Translate job has no document.", code="invalid_job", status_code=422)
    document = ctx.storage.get_document(document_id)
    source = ctx.storage.source_pdf_path(document_id)
    target_lang = str(ctx.job.payload.get("target_lang") or "")
    model = ctx.job.payload.get("model")
    client = create_ai_provider(ctx.settings)
    result = translate_document(
        document,
        target_lang,
        client,
        model=str(model) if model else None,
        pdf_path=str(source),
        cache=ctx.storage,
        progress=ctx.progress,
    )
    saved = persist_translation(ctx.storage, document_id, result)
    return saved.model_dump(mode="json"), None


DEFAULT_HANDLERS: dict[str, Handler] = {
    "analyze": _handle_analyze,
    "ocr": _handle_ocr,
    "translate": _handle_translate,
}


class JobRunner:
    def __init__(
        self,
        storage: Storage,
        settings: Settings,
        handlers: dict[str, Handler] | None = None,
    ) -> None:
        self.storage = storage
        self.settings = settings
        self.handlers = dict(DEFAULT_HANDLERS)
        if handlers:
            self.handlers.update(handlers)
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        queued = self.storage.recover_jobs()
        for job_id in queued:
            self._queue.put(job_id)
        self._thread = threading.Thread(target=self._worker, name="paperstruct-jobs", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def enqueue(self, job_id: str) -> None:
        self._queue.put(job_id)

    def submit(
        self,
        kind: str,
        document_id: str | None,
        payload: dict[str, Any] | None = None,
        *,
        dedupe: bool = False,
    ) -> Job:
        if dedupe and document_id is not None:
            existing = self.storage.find_active_job(document_id, kind)
            if existing is not None and existing.payload == (payload or {}):
                return existing
        job = self.storage.create_job(document_id, kind, payload or {})
        if self.running:
            self.enqueue(job.id)
        return job

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                job_id = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if job_id is None:
                break
            claimed = self.storage.claim_job(job_id)
            if claimed is None:
                continue
            self._process(claimed)

    def _process(self, job: Job) -> None:
        handler = self.handlers.get(job.kind)
        if handler is None:
            self.storage.fail_job(
                job.id,
                {"code": "unknown_job_kind", "message": f"No handler for job kind {job.kind!r}."},
            )
            return
        last_update: dict[str, Any] = {"time": 0.0, "stage": None}

        def progress(percent: float, stage: str, message: str = "") -> None:
            now = time.monotonic()
            changed = stage != last_update["stage"] or percent >= 100.0 or now - last_update["time"] >= 0.25
            if changed:
                self.storage.update_job_progress(job.id, percent, stage, message)
                last_update["time"] = now
                last_update["stage"] = stage

        ctx = JobContext(job=job, storage=self.storage, settings=self.settings, progress=progress)
        try:
            result, artifact = handler(ctx)
            artifact = artifact or {}
            self.storage.complete_job(
                job.id,
                result,
                artifact_path=artifact.get("artifact_path"),
                artifact_filename=artifact.get("artifact_filename"),
                artifact_media_type=artifact.get("artifact_media_type"),
            )
        except AppError as exc:
            logger.info("Job %s (%s) failed: %s", job.id, job.kind, exc.message)
            self.storage.fail_job(job.id, exc.payload())
        except Exception as exc:  # pragma: no cover - defensive worker boundary
            logger.exception("Job %s (%s) crashed", job.id, job.kind)
            self.storage.fail_job(
                job.id,
                {"code": "internal_error", "message": "The job failed unexpectedly.", "detail": str(exc)},
            )
