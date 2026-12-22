"""FastAPI application: canonical /api/v1 API, job resources and built UI."""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from fastapi import Body, FastAPI, File, Header, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from paperstruct import __version__
from paperstruct.ai import (
    answer_question,
    normalize_target_language,
    plan_chat,
    review_cache_key,
    review_document,
    translate_document,
)
from paperstruct.config import Settings, get_settings
from paperstruct.convert import convert_document
from paperstruct.errors import (
    AppError,
    FileTooLargeError,
    InvalidPdfError,
    NotFoundError,
)
from paperstruct.formulas import formula_available, formula_models_cached
from paperstruct.ingest import validate_pdf_file
from paperstruct.jobs import JobRunner, persist_translation
from paperstruct.model_store import list_models
from paperstruct.ocr import SUPPORTED_OCR_LANGUAGES, resolve_ocr_language
from paperstruct.pipeline import analyze_pdf
from paperstruct.providers import AIProvider, create_ai_provider
from paperstruct.render import image_to_jpeg_bytes, image_to_png_bytes, render_page
from paperstruct.schema import (
    SCHEMA_VERSION,
    AnalyzeOptions,
    ConvertFormat,
    ConvertOptions,
    Document,
)
from paperstruct.storage import DocumentRecord, Storage
from paperstruct.table_models import table_model_available, table_model_cached

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Request models


class AnalyzeRequest(AnalyzeOptions):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    run_async: bool = Field(default=False, alias="async")

    def to_options(self) -> AnalyzeOptions:
        return AnalyzeOptions(**self.model_dump(exclude={"run_async"}))


class OcrRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lang: str = Field(default="en", min_length=1, max_length=32)


class TranslateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    target_lang: str = Field(min_length=1, max_length=40)
    model: str | None = None
    run_async: bool = Field(default=False, alias="async")


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=6000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=4000)
    model: str | None = None
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | None = None


# ---------------------------------------------------------------------------
# Helpers


def _content_disposition(filename: str, *, inline: bool = False) -> str:
    kind = "inline" if inline else "attachment"
    fallback = "".join(char if 32 <= ord(char) < 127 and char not in '"\\' else "_" for char in filename)
    fallback = fallback or "document"
    return f"{kind}; filename=\"{fallback}\"; filename*=UTF-8''{quote(filename)}"


def _enrich_document(document: Document) -> Document:
    for page in document.pages:
        page.image = f"/api/v1/documents/{document.id}/pages/{page.number}/image"
    return document


def _record_payload(record: DocumentRecord) -> dict[str, Any]:
    payload = record.model_dump(mode="json")
    payload["analyzed"] = record.status == "analyzed"
    payload["document_url"] = f"/api/v1/documents/{record.id}"
    return payload


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", "unknown"))


def _error_payload(code: str, message: str, detail: Any = None) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, "detail": detail}}


# ---------------------------------------------------------------------------
# Application factory


def create_app(settings: Settings | None = None, *, ai_provider: AIProvider | None = None) -> FastAPI:
    active_settings = settings or get_settings()
    storage = Storage(active_settings)
    runner = JobRunner(storage, active_settings)
    provider = ai_provider or create_ai_provider(active_settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        active_settings.ensure_directories()
        runner.start()
        try:
            yield
        finally:
            runner.stop()

    app = FastAPI(
        title="Paperstruct",
        version=__version__,
        description=(
            "Turn any PDF into structured, readable content. Canonical /api/v1 API with "
            "page layout, OCR, Markdown/HTML/JSON export and optional local AI via Ollama."
        ),
        lifespan=lifespan,
        openapi_tags=[
            {"name": "documents", "description": "Upload, inspect, edit and export documents."},
            {"name": "jobs", "description": "Background jobs with progress and artifacts."},
            {"name": "ai", "description": "Optional local AI: chat with citations, translation and review."},
            {"name": "system", "description": "Service info, models and health."},
        ],
    )
    app.state.settings = active_settings
    app.state.storage = storage
    app.state.runner = runner
    app.state.ai = provider

    # ----------------------------------------------------------- error handling

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.payload(), "request_id": _request_id(request)},
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        detail = [
            {"loc": list(error.get("loc", [])), "msg": error.get("msg", ""), "type": error.get("type", "")}
            for error in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "Request validation failed.",
                    "detail": jsonable_encoder(detail),
                },
                "request_id": _request_id(request),
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        message = str(exc.detail) if exc.detail else "Request failed."
        detail = None if isinstance(exc.detail, str) else jsonable_encoder(exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": code, "message": message, "detail": detail}, "request_id": _request_id(request)},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "An unexpected error occurred.",
                    "detail": None,
                },
                "request_id": _request_id(request),
            },
        )

    @app.middleware("http")
    async def request_context(request: Request, call_next: Any) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        request.state.request_id = request_id[:64]
        started = time.perf_counter()
        response: Response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        logger.info(
            "%s %s %s -> %s %.0fms",
            request.state.request_id,
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - started) * 1000,
        )
        return response

    # ------------------------------------------------------------------ system

    @app.get("/api/v1/health", tags=["system"])
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/v1/info", tags=["system"])
    async def info() -> dict[str, Any]:
        ai_status = await run_in_threadpool(provider.status)
        models_info = await run_in_threadpool(list_models, active_settings)
        try:
            import onnxruntime as ort

            providers = list(ort.get_available_providers())
            ort_version = ort.__version__
        except Exception:
            providers = []
            ort_version = None
        formula_installed = formula_available()
        formula_cached = formula_models_cached(active_settings) if formula_installed else False
        table_model_installed = table_model_available()
        table_model_cached_models = (
            table_model_cached(active_settings) if table_model_installed else False
        )
        index_path = (active_settings.web_dist or Path(__file__).parent / "web" / "dist") / "index.html"
        layout_backends = [model.as_dict() for model in models_info if model.kind == "layout"]
        return {
            "name": "paperstruct",
            "version": __version__,
            "schema_version": SCHEMA_VERSION,
            "layout_backends": layout_backends,
            "default_layout": "pp-doclayout-v4",
            "capabilities": {
                "ocr": True,
                "ocr_languages": SUPPORTED_OCR_LANGUAGES,
                "tables": True,
                "table_model": table_model_installed,
                "table_model_cached": table_model_cached_models,
                "formulas": formula_installed,
                "formula_models_cached": formula_cached,
                "translation": ai_status["ready"],
                "assistant": ai_status["ready"],
                "ai_review": ai_status["ready"],
            },
            "device": {
                "configured": active_settings.device,
                "onnxruntime_version": ort_version,
                "onnx_providers": providers,
            },
            "ai": ai_status,
            "limits": {
                "max_upload_mb": active_settings.max_upload_mb,
                "max_pages": active_settings.max_pages,
                "sync_page_limit": active_settings.sync_page_limit,
            },
            "ui_available": index_path.exists(),
        }

    @app.get("/api/v1/models", tags=["system"])
    async def models() -> dict[str, Any]:
        entries = await run_in_threadpool(list_models, active_settings)
        return {"models": [item.as_dict() for item in entries], "model_dir": str(active_settings.model_dir)}

    # --------------------------------------------------------------- documents

    @app.post("/api/v1/documents", status_code=201, tags=["documents"])
    async def upload_document(file: UploadFile = File(...)) -> dict[str, Any]:
        temp_root = Path(tempfile.mkdtemp(prefix="upload-", dir=active_settings.tmp_dir))
        temp_path = temp_root / "upload.pdf"
        max_bytes = (
            active_settings.max_upload_mb * 1024 * 1024
            if active_settings.max_upload_mb is not None
            else None
        )
        total = 0
        try:
            with temp_path.open("wb") as handle:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if max_bytes is not None and total > max_bytes:
                        raise FileTooLargeError(
                            f"Upload exceeds the {active_settings.max_upload_mb} MB limit.",
                            detail={"max_upload_mb": active_settings.max_upload_mb},
                        )
                    handle.write(chunk)
            if total == 0:
                raise InvalidPdfError("Uploaded file is empty.")
            page_count = await run_in_threadpool(
                validate_pdf_file, temp_path, max_pages=active_settings.max_pages
            )
            record = await run_in_threadpool(
                storage.save_upload_file, file.filename, temp_path, page_count
            )
            return _record_payload(record)
        finally:
            await file.close()
            shutil.rmtree(temp_root, ignore_errors=True)

    @app.get("/api/v1/documents", tags=["documents"])
    async def list_documents(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any]:
        records = await run_in_threadpool(storage.list_documents, limit=limit)
        return {"documents": [_record_payload(record) for record in records], "total": len(records)}

    @app.get("/api/v1/documents/{document_id}", tags=["documents"])
    async def get_document(document_id: str) -> dict[str, Any]:
        document = await run_in_threadpool(storage.get_document, document_id)
        return _enrich_document(document).model_dump(mode="json")

    @app.put("/api/v1/documents/{document_id}", tags=["documents"])
    async def replace_document(document_id: str, document: Document = Body(...)) -> dict[str, Any]:
        if document.id != document_id:
            raise AppError(
                "Document id in body does not match the URL.",
                code="document_id_mismatch",
                status_code=422,
            )
        saved = await run_in_threadpool(storage.save_document_edits, document)
        return _enrich_document(saved).model_dump(mode="json")

    @app.delete("/api/v1/documents/{document_id}", status_code=204, tags=["documents"])
    async def delete_document(document_id: str) -> Response:
        await run_in_threadpool(storage.delete_document, document_id)
        return Response(status_code=204)

    @app.get("/api/v1/documents/{document_id}/pdf", tags=["documents"])
    async def get_pdf(document_id: str) -> Response:
        record = await run_in_threadpool(storage.get_document_record, document_id)
        path = await run_in_threadpool(storage.source_pdf_path, document_id)
        return FileResponse(
            path,
            media_type="application/pdf",
            filename=record.filename,
            content_disposition_type="inline",
        )

    @app.get("/api/v1/documents/{document_id}/pages/{page_number}/image", tags=["documents"])
    async def get_page_image(
        document_id: str,
        page_number: int,
        dpi: int = Query(default=144, ge=72, le=300),
        image_format: Literal["jpeg", "png"] = Query(default="jpeg", alias="format"),
    ) -> Response:
        record = await run_in_threadpool(storage.get_document_record, document_id)
        if page_number < 1 or page_number > record.page_count:
            raise NotFoundError(
                f"Page {page_number} does not exist (document has {record.page_count} page(s)).",
                code="page_not_found",
            )
        path = await run_in_threadpool(storage.source_pdf_path, document_id)
        image = await run_in_threadpool(render_page, path, page_number, dpi=dpi)
        content = image_to_png_bytes(image) if image_format == "png" else image_to_jpeg_bytes(image)
        return Response(
            content=content,
            media_type="image/png" if image_format == "png" else "image/jpeg",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @app.post("/api/v1/documents/{document_id}/analyze", tags=["documents"])
    async def analyze_document(
        document_id: str,
        payload: AnalyzeRequest | None = Body(default=None),
        async_query: bool = Query(default=False, alias="async"),
        prefer: str | None = Header(default=None, alias="Prefer"),
    ) -> Response:
        record = await run_in_threadpool(storage.get_document_record, document_id)
        request_payload = payload or AnalyzeRequest()
        options = request_payload.to_options()
        want_async = (
            request_payload.run_async
            or async_query
            or bool(prefer and "respond-async" in prefer.lower())
            or record.page_count > active_settings.sync_page_limit
        )
        if want_async:
            job = await run_in_threadpool(
                runner.submit,
                "analyze",
                document_id,
                {"options": options.model_dump(mode="json")},
                dedupe=True,
            )
            return JSONResponse(
                job.public_dict(),
                status_code=202,
                headers={"Location": f"/api/v1/jobs/{job.id}"},
            )
        source = await run_in_threadpool(storage.source_pdf_path, document_id)
        document = await run_in_threadpool(
            analyze_pdf,
            source,
            options,
            settings=active_settings,
            document_id=document_id,
            filename=record.filename,
        )
        saved = await run_in_threadpool(
            storage.save_analysis, document, options=options.model_dump(mode="json")
        )
        return JSONResponse(_enrich_document(saved).model_dump(mode="json"))

    @app.post("/api/v1/documents/{document_id}/convert", tags=["documents"])
    async def convert_document_endpoint(
        document_id: str,
        payload: ConvertOptions | None = Body(default=None),
        fmt: ConvertFormat | None = Query(default=None, alias="format"),
    ) -> Response:
        options = payload or ConvertOptions()
        if fmt is not None:
            options = options.model_copy(update={"format": fmt})
        document = await run_in_threadpool(storage.get_document, document_id)
        pdf_path = await run_in_threadpool(storage.source_pdf_path, document_id)
        result = await run_in_threadpool(convert_document, document, options, pdf_path=pdf_path)
        return Response(
            content=result.content_bytes,
            media_type=result.media_type,
            headers={"Content-Disposition": _content_disposition(result.filename)},
        )

    # -------------------------------------------------------------------- jobs

    @app.get("/api/v1/jobs", tags=["jobs"])
    async def list_jobs(
        document_id: str | None = None,
        active: bool = False,
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, Any]:
        jobs = await run_in_threadpool(
            storage.list_jobs, document_id=document_id, active_only=active, limit=limit
        )
        return {"jobs": [job.public_dict() for job in jobs], "total": len(jobs)}

    @app.get("/api/v1/jobs/{job_id}", tags=["jobs"])
    async def get_job(job_id: str) -> dict[str, Any]:
        job = await run_in_threadpool(storage.get_job, job_id)
        return job.public_dict()

    @app.get("/api/v1/jobs/{job_id}/artifact", tags=["jobs"])
    async def get_job_artifact(job_id: str) -> Response:
        job = await run_in_threadpool(storage.get_job, job_id)
        if not job.artifact_path:
            raise NotFoundError("This job has no downloadable artifact.", code="artifact_not_found")
        path = Path(job.artifact_path)
        if not path.exists():
            raise NotFoundError("The job artifact is no longer available.", code="artifact_not_found")
        return FileResponse(
            path,
            media_type=job.artifact_media_type or "application/octet-stream",
            filename=job.artifact_filename or path.name,
        )

    @app.post("/api/v1/jobs/{job_id}/cancel", tags=["jobs"])
    async def cancel_job(job_id: str) -> dict[str, Any]:
        job = await run_in_threadpool(storage.cancel_job, job_id)
        return job.public_dict()

    # --------------------------------------------------------------------- OCR

    @app.post("/api/v1/documents/{document_id}/ocr", status_code=202, tags=["documents"])
    async def start_ocr(
        document_id: str, payload: OcrRequest | None = Body(default=None)
    ) -> Response:
        await run_in_threadpool(storage.get_document_record, document_id)
        request_payload = payload or OcrRequest()
        try:
            resolve_ocr_language(request_payload.lang)
        except ValueError as exc:
            raise AppError(str(exc), code="invalid_language", status_code=422) from exc
        job = await run_in_threadpool(
            runner.submit, "ocr", document_id, {"lang": request_payload.lang}, dedupe=True
        )
        return JSONResponse(
            job.public_dict(),
            status_code=202,
            headers={"Location": f"/api/v1/jobs/{job.id}"},
        )

    # ----------------------------------------------------------------------- AI

    @app.post("/api/v1/documents/{document_id}/translate", tags=["ai"])
    async def translate_endpoint(
        document_id: str,
        payload: TranslateRequest = Body(...),
        async_query: bool = Query(default=False, alias="async"),
    ) -> Response:
        record = await run_in_threadpool(storage.get_document_record, document_id)
        language_code, _language_name = normalize_target_language(payload.target_lang)
        document = await run_in_threadpool(storage.get_document, document_id)
        resolved_model = await run_in_threadpool(provider.resolve_model, payload.model)
        if payload.run_async or async_query or record.page_count > active_settings.sync_page_limit:
            job = await run_in_threadpool(
                runner.submit,
                "translate",
                document_id,
                {"target_lang": language_code, "model": resolved_model},
                dedupe=True,
            )
            return JSONResponse(
                job.public_dict(),
                status_code=202,
                headers={"Location": f"/api/v1/jobs/{job.id}"},
            )
        source = await run_in_threadpool(storage.source_pdf_path, document_id)
        result = await run_in_threadpool(
            translate_document,
            document,
            language_code,
            provider,
            model=resolved_model,
            pdf_path=str(source),
            cache=storage,
        )
        saved = await run_in_threadpool(persist_translation, storage, document_id, result)
        return JSONResponse(saved.model_dump(mode="json"))

    @app.get("/api/v1/documents/{document_id}/translations", tags=["ai"])
    async def list_translations(document_id: str) -> dict[str, Any]:
        translations = await run_in_threadpool(storage.list_translations, document_id)
        return {
            "document_id": document_id,
            "translations": [translation.model_dump(mode="json") for translation in translations],
            "total": len(translations),
        }

    @app.get(
        "/api/v1/documents/{document_id}/translations/{translation_id}",
        tags=["ai"],
    )
    async def get_translation(document_id: str, translation_id: str) -> dict[str, Any]:
        stored = await run_in_threadpool(storage.get_translation, document_id, translation_id)
        return {
            "translation_id": stored.id,
            "created_at": stored.created_at,
            "target_lang": stored.target_lang,
            "language_name": stored.language_name,
            "model": stored.model,
            "markdown": stored.markdown,
            "html": stored.html,
            "document": stored.document.model_dump(mode="json"),
        }

    @app.delete(
        "/api/v1/documents/{document_id}/translations/{translation_id}",
        status_code=204,
        tags=["ai"],
    )
    async def delete_translation(document_id: str, translation_id: str) -> Response:
        await run_in_threadpool(storage.delete_translation, document_id, translation_id)
        return Response(status_code=204)

    @app.post("/api/v1/documents/{document_id}/chat", tags=["ai"])
    async def chat_endpoint(document_id: str, payload: ChatRequest = Body(...)) -> dict[str, Any]:
        document = await run_in_threadpool(storage.get_document, document_id)
        history = [message.model_dump() for message in payload.history]
        result = await run_in_threadpool(
            answer_question,
            document,
            payload.question,
            provider,
            model=payload.model,
            history=history,
        )
        return result.model_dump(mode="json")

    @app.post("/api/v1/documents/{document_id}/chat/stream", tags=["ai"])
    async def chat_stream_endpoint(document_id: str, payload: ChatRequest = Body(...)) -> Response:
        document = await run_in_threadpool(storage.get_document, document_id)
        history = [message.model_dump() for message in payload.history]
        plan = await run_in_threadpool(
            plan_chat,
            document,
            payload.question,
            provider,
            model=payload.model,
            history=history,
        )

        async def event_generator() -> AsyncIterator[str]:
            yield _sse({"type": "meta", "model": plan.model, "grounded": plan.fallback is None})
            try:
                if plan.fallback is not None:
                    yield _sse({"type": "token", "content": plan.fallback})
                else:
                    async for token in provider.astream_chat(plan.messages, plan.model, temperature=0.1):
                        yield _sse({"type": "token", "content": token})
                yield _sse(
                    {
                        "type": "citations",
                        "citations": [citation.model_dump(mode="json") for citation in plan.citations],
                    }
                )
                yield _sse({"type": "done"})
            except AppError as exc:
                yield _sse({"type": "error", "error": exc.payload()})
            except Exception:
                logger.exception("Chat stream failed for job document %s", document_id)
                yield _sse(
                    {
                        "type": "error",
                        "error": {"code": "internal_error", "message": "Chat stream failed."},
                    }
                )

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/v1/documents/{document_id}/ai/review", tags=["ai"])
    async def review_endpoint(
        document_id: str, payload: ReviewRequest | None = Body(default=None)
    ) -> dict[str, Any]:
        request_payload = payload or ReviewRequest()
        document = await run_in_threadpool(storage.get_document, document_id)
        resolved_model = await run_in_threadpool(provider.resolve_model, request_payload.model)
        cache_key = review_cache_key(
            document, resolved_model, "review", provider_id=provider.provider_id
        )
        cached = await run_in_threadpool(storage.get_cache, cache_key)
        if isinstance(cached, dict):
            try:
                result = await run_in_threadpool(
                    lambda: _validate_review(cached)
                )
                return result
            except Exception:
                logger.debug("Ignoring invalid cached review result")
        result = await run_in_threadpool(review_document, document, provider, model=resolved_model)
        payload_data = result.model_dump(mode="json")
        await run_in_threadpool(storage.set_cache, cache_key, payload_data)
        return payload_data

    # --------------------------------------------------------------- static UI

    web_dist = active_settings.web_dist or Path(__file__).resolve().parent / "web" / "dist"
    root_info = {
        "name": "Paperstruct",
        "version": __version__,
        "docs": "/docs",
        "api": "/api/v1",
    }

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa_fallback(full_path: str) -> Response:
        if full_path.startswith("api/") or full_path == "api":
            raise NotFoundError("Endpoint not found.", code="not_found")
        index = web_dist / "index.html"
        if not index.exists():
            if not full_path:
                return JSONResponse(root_info)
            raise NotFoundError("Not found.", code="not_found")
        if full_path:
            candidate = (web_dist / full_path).resolve()
            try:
                inside = candidate.is_relative_to(web_dist.resolve())
            except Exception:
                inside = False
            if inside and candidate.is_file():
                suffix = candidate.suffix.lower()
                media_type = None
                if suffix in {".js", ".mjs"}:
                    media_type = "text/javascript"
                elif suffix == ".css":
                    media_type = "text/css"
                elif suffix == ".svg":
                    media_type = "image/svg+xml"
                return FileResponse(candidate, media_type=media_type)
        return FileResponse(index, media_type="text/html")

    return app


def _validate_review(cached: dict[str, Any]) -> dict[str, Any]:
    from paperstruct.ai import ReviewResult

    result = ReviewResult.model_validate(cached)
    result.cached = True
    return result.model_dump(mode="json")
