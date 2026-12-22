"""Paperstruct exception hierarchy and API error payloads."""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    """Base error with a stable machine-readable code and HTTP status."""

    code = "error"
    status_code = 400

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        detail: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        self.detail = detail

    def payload(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "detail": self.detail}


class InvalidPdfError(AppError):
    code = "invalid_pdf"
    status_code = 422


class NotFoundError(AppError):
    code = "not_found"
    status_code = 404


class DocumentNotFoundError(NotFoundError):
    code = "document_not_found"


class JobNotFoundError(NotFoundError):
    code = "job_not_found"


class TranslationNotFoundError(NotFoundError):
    code = "translation_not_found"


class NotAnalyzedError(AppError):
    code = "document_not_analyzed"
    status_code = 409


class FileTooLargeError(AppError):
    code = "file_too_large"
    status_code = 413


class TooManyPagesError(AppError):
    code = "too_many_pages"
    status_code = 422


class ModelUnavailableError(AppError):
    code = "model_unavailable"
    status_code = 503


class OcrUnavailableError(AppError):
    code = "ocr_unavailable"
    status_code = 503


class AiUnavailableError(AppError):
    code = "ai_unavailable"
    status_code = 503


class AiModelError(AppError):
    code = "ai_model_error"
    status_code = 502
