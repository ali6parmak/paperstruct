"""SQLite + filesystem persistence for documents, jobs and AI caches."""

from __future__ import annotations

import json
import logging
import shutil
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from paperstruct.config import Settings
from paperstruct.errors import (
    DocumentNotFoundError,
    JobNotFoundError,
    NotAnalyzedError,
    TranslationNotFoundError,
)
from paperstruct.schema import Document, utc_now

logger = logging.getLogger(__name__)

DocumentStatus = Literal["uploaded", "analyzing", "analyzed", "failed"]
JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]


class JobError(BaseModel):
    code: str
    message: str
    detail: Any = None


class DocumentRecord(BaseModel):
    id: str
    filename: str
    page_count: int = 0
    size_bytes: int = 0
    status: DocumentStatus = "uploaded"
    title: str | None = None
    created_at: str
    updated_at: str
    analyzed_at: str | None = None
    analysis_options: dict[str, Any] | None = None


class TranslationSummary(BaseModel):
    id: str
    document_id: str
    target_lang: str
    language_name: str
    model: str
    created_at: str


class StoredTranslation(TranslationSummary):
    markdown: str
    html: str
    document: Document


class Job(BaseModel):
    id: str
    document_id: str | None = None
    kind: str
    status: JobStatus = "queued"
    progress: float = 0.0
    stage: str = ""
    message: str = ""
    result: Any = None
    error: JobError | None = None
    artifact_filename: str | None = None
    artifact_media_type: str | None = None
    artifact_size_bytes: int | None = None
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict, exclude=True)
    artifact_path: str | None = Field(default=None, exclude=True)

    def public_dict(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        data["artifact_url"] = f"/api/v1/jobs/{self.id}/artifact" if self.artifact_path else None
        return data


def _now() -> str:
    return utc_now().isoformat()


def _safe_filename(filename: str | None) -> str:
    name = Path(filename or "document.pdf").name
    name = "".join(char for char in name if char >= " " and char != "\x7f").strip()
    return name[:255] or "document.pdf"


class Storage:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        settings.ensure_directories()
        self.db_path = settings.db_path
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA busy_timeout=10000")
            connection.execute("PRAGMA foreign_keys=ON")
            yield connection
        finally:
            connection.close()

    def _init_schema(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    page_count INTEGER NOT NULL DEFAULT 0,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'uploaded',
                    title TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    analyzed_at TEXT,
                    analysis_options TEXT,
                    document_json TEXT
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    document_id TEXT,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    progress REAL NOT NULL DEFAULT 0,
                    stage TEXT NOT NULL DEFAULT '',
                    message TEXT NOT NULL DEFAULT '',
                    payload TEXT NOT NULL DEFAULT '{}',
                    result TEXT,
                    error TEXT,
                    artifact_path TEXT,
                    artifact_filename TEXT,
                    artifact_media_type TEXT,
                    artifact_size_bytes INTEGER,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_jobs_document ON jobs(document_id, kind, status);
                CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, created_at);
                CREATE TABLE IF NOT EXISTS ai_cache (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS translations (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    target_lang TEXT NOT NULL,
                    language_name TEXT NOT NULL,
                    model TEXT NOT NULL,
                    markdown TEXT NOT NULL,
                    html TEXT NOT NULL,
                    document_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_translations_document
                    ON translations(document_id, created_at DESC);
                CREATE TABLE IF NOT EXISTS translation_cache (
                    key TEXT PRIMARY KEY,
                    translated TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    # ------------------------------------------------------------------ documents

    def _row_to_document_record(self, row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            id=row["id"],
            filename=row["filename"],
            page_count=row["page_count"],
            size_bytes=row["size_bytes"],
            status=row["status"],
            title=row["title"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            analyzed_at=row["analyzed_at"],
            analysis_options=json.loads(row["analysis_options"]) if row["analysis_options"] else None,
        )

    def save_upload(self, filename: str | None, data: bytes, page_count: int) -> DocumentRecord:
        document_id = uuid.uuid4().hex
        now = _now()
        safe_name = _safe_filename(filename)
        document_dir = self.settings.documents_dir / document_id
        document_dir.mkdir(parents=True, exist_ok=False)
        source = document_dir / "source.pdf"
        temp = document_dir / "source.pdf.part"
        try:
            temp.write_bytes(data)
            temp.replace(source)
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO documents (id, filename, page_count, size_bytes, status, created_at, updated_at)
                    VALUES (?, ?, ?, ?, 'uploaded', ?, ?)
                    """,
                    (document_id, safe_name, page_count, len(data), now, now),
                )
        except Exception:
            shutil.rmtree(document_dir, ignore_errors=True)
            raise
        return self.get_document_record(document_id)

    def save_upload_file(self, filename: str | None, file_path: str | Path, page_count: int) -> DocumentRecord:
        """Move an already-validated temp PDF into a new document directory."""
        document_id = uuid.uuid4().hex
        now = _now()
        safe_name = _safe_filename(filename)
        document_dir = self.settings.documents_dir / document_id
        document_dir.mkdir(parents=True, exist_ok=False)
        source = document_dir / "source.pdf"
        try:
            shutil.move(str(file_path), str(source))
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO documents (id, filename, page_count, size_bytes, status, created_at, updated_at)
                    VALUES (?, ?, ?, ?, 'uploaded', ?, ?)
                    """,
                    (document_id, safe_name, page_count, source.stat().st_size, now, now),
                )
        except Exception:
            shutil.rmtree(document_dir, ignore_errors=True)
            raise
        return self.get_document_record(document_id)

    def get_document_record(self, document_id: str) -> DocumentRecord:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        if row is None:
            raise DocumentNotFoundError(f"Document {document_id!r} was not found.")
        return self._row_to_document_record(row)

    def list_documents(self, *, limit: int = 100) -> list[DocumentRecord]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM documents ORDER BY updated_at DESC, rowid DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._row_to_document_record(row) for row in rows]

    def source_pdf_path(self, document_id: str) -> Path:
        record = self.get_document_record(document_id)
        path = self.settings.documents_dir / record.id / "source.pdf"
        if not path.exists():
            raise DocumentNotFoundError(f"Source PDF for document {document_id!r} is missing.")
        return path

    def get_document(self, document_id: str) -> Document:
        self.get_document_record(document_id)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT document_json, status FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        if row is None:
            raise DocumentNotFoundError(f"Document {document_id!r} was not found.")
        if row["status"] != "analyzed" or not row["document_json"]:
            raise NotAnalyzedError(f"Document {document_id!r} has not been analyzed yet.")
        document = Document.model_validate_json(row["document_json"])
        return document

    def save_analysis(
        self,
        document: Document,
        *,
        options: dict[str, Any] | None = None,
    ) -> Document:
        record = self.get_document_record(document.id)
        now = _now()
        updated = document.model_copy(update={"updated_at": utc_now()})
        payload = updated.model_dump_json()
        if options is not None:
            serialized_options: str | None = json.dumps(options)
        elif record.analysis_options is not None:
            serialized_options = json.dumps(record.analysis_options)
        else:
            serialized_options = None
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE documents
                SET page_count = ?, status = 'analyzed', title = ?, analyzed_at = ?, updated_at = ?,
                    analysis_options = ?, document_json = ?
                WHERE id = ?
                """,
                (
                    len(updated.pages),
                    updated.title,
                    now,
                    now,
                    serialized_options,
                    payload,
                    updated.id,
                ),
            )
        return updated

    def save_document_edits(self, document: Document) -> Document:
        record = self.get_document_record(document.id)
        if record.status != "analyzed":
            raise NotAnalyzedError(f"Document {document.id!r} has not been analyzed yet.")
        now = _now()
        updated = document.model_copy(update={"updated_at": utc_now()})
        payload = updated.model_dump_json()
        with self._connect() as connection:
            connection.execute(
                "UPDATE documents SET title = ?, updated_at = ?, document_json = ? WHERE id = ?",
                (updated.title, now, payload, updated.id),
            )
        return updated

    def delete_document(self, document_id: str) -> None:
        record = self.get_document_record(document_id)
        with self._connect() as connection:
            jobs = connection.execute("SELECT id FROM jobs WHERE document_id = ?", (document_id,)).fetchall()
            connection.execute("DELETE FROM jobs WHERE document_id = ?", (document_id,))
            connection.execute("DELETE FROM translations WHERE document_id = ?", (document_id,))
            connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        shutil.rmtree(self.settings.documents_dir / record.id, ignore_errors=True)
        for job in jobs:
            shutil.rmtree(self.settings.jobs_dir / job["id"], ignore_errors=True)

    # ----------------------------------------------------------------------- jobs

    def _row_to_job(self, row: sqlite3.Row) -> Job:
        return Job(
            id=row["id"],
            document_id=row["document_id"],
            kind=row["kind"],
            status=row["status"],
            progress=row["progress"],
            stage=row["stage"],
            message=row["message"],
            payload=json.loads(row["payload"]) if row["payload"] else {},
            result=json.loads(row["result"]) if row["result"] else None,
            error=JobError.model_validate(json.loads(row["error"])) if row["error"] else None,
            artifact_path=row["artifact_path"],
            artifact_filename=row["artifact_filename"],
            artifact_media_type=row["artifact_media_type"],
            artifact_size_bytes=row["artifact_size_bytes"],
            created_at=row["created_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
        )

    def create_job(self, document_id: str | None, kind: str, payload: dict[str, Any] | None = None) -> Job:
        job_id = uuid.uuid4().hex
        now = _now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO jobs (id, document_id, kind, status, stage, payload, created_at)
                VALUES (?, ?, ?, 'queued', 'Queued', ?, ?)
                """,
                (job_id, document_id, kind, json.dumps(payload or {}, default=str), now),
            )
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> Job:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise JobNotFoundError(f"Job {job_id!r} was not found.")
        return self._row_to_job(row)

    def find_active_job(self, document_id: str, kind: str) -> Job | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM jobs WHERE document_id = ? AND kind = ? AND status IN ('queued', 'running')
                ORDER BY created_at DESC LIMIT 1
                """,
                (document_id, kind),
            ).fetchone()
        return self._row_to_job(row) if row is not None else None

    def list_jobs(
        self,
        *,
        document_id: str | None = None,
        active_only: bool = False,
        limit: int = 50,
    ) -> list[Job]:
        clauses: list[str] = []
        params: list[Any] = []
        if document_id:
            clauses.append("document_id = ?")
            params.append(document_id)
        if active_only:
            clauses.append("status IN ('queued', 'running')")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM jobs {where} ORDER BY created_at DESC, rowid DESC LIMIT ?",
                params,
            ).fetchall()
        return [self._row_to_job(row) for row in rows]

    def queued_job_ids(self) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id FROM jobs WHERE status = 'queued' ORDER BY created_at, rowid"
            ).fetchall()
        return [row["id"] for row in rows]

    def claim_job(self, job_id: str) -> Job | None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                now = _now()
                cursor = connection.execute(
                    """
                    UPDATE jobs SET status = 'running', started_at = ?, stage = 'Starting',
                                    message = '', progress = 0, finished_at = NULL, error = NULL
                    WHERE id = ? AND status = 'queued'
                    """,
                    (now, job_id),
                )
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        if cursor.rowcount == 0:
            return None
        return self.get_job(job_id)

    def update_job_progress(
        self, job_id: str, progress: float, stage: str, message: str = ""
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE jobs SET progress = ?, stage = ?, message = ?
                WHERE id = ? AND status = 'running'
                """,
                (max(0.0, min(100.0, float(progress))), stage[:80], message[:500], job_id),
            )

    def complete_job(
        self,
        job_id: str,
        result: Any,
        *,
        artifact_path: str | Path | None = None,
        artifact_filename: str | None = None,
        artifact_media_type: str | None = None,
    ) -> Job:
        now = _now()
        path = str(artifact_path) if artifact_path is not None else None
        size = Path(path).stat().st_size if path and Path(path).exists() else None
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE jobs
                SET status = 'succeeded', progress = 100, stage = 'Done', message = '',
                    result = ?, finished_at = ?, artifact_path = ?, artifact_filename = ?,
                    artifact_media_type = ?, artifact_size_bytes = ?
                WHERE id = ?
                """,
                (
                    json.dumps(result, ensure_ascii=False, default=str),
                    now,
                    path,
                    artifact_filename,
                    artifact_media_type,
                    size,
                    job_id,
                ),
            )
        return self.get_job(job_id)

    def fail_job(self, job_id: str, error: dict[str, Any]) -> Job:
        now = _now()
        message = str(error.get("message", "Job failed"))
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE jobs
                SET status = 'failed', stage = 'Failed', message = ?, error = ?, finished_at = ?
                WHERE id = ? AND status != 'cancelled'
                """,
                (message[:500], json.dumps(error, ensure_ascii=False, default=str), now, job_id),
            )
        return self.get_job(job_id)

    def cancel_job(self, job_id: str) -> Job:
        job = self.get_job(job_id)
        if job.status == "queued":
            with self._connect() as connection:
                connection.execute(
                    "UPDATE jobs SET status = 'cancelled', stage = 'Cancelled', finished_at = ? WHERE id = ? AND status = 'queued'",
                    (_now(), job_id),
                )
        return self.get_job(job_id)

    def recover_jobs(self) -> list[str]:
        """Requeue jobs left running by a previous process; return queued job ids."""
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE jobs SET status = 'queued', progress = 0, stage = 'Queued',
                                started_at = NULL, message = 'Recovered after restart'
                WHERE status = 'running'
                """
            )
            rows = connection.execute(
                "SELECT id FROM jobs WHERE status = 'queued' ORDER BY created_at, rowid"
            ).fetchall()
        return [row["id"] for row in rows]

    # --------------------------------------------------------------- translations

    def save_translation(
        self,
        document_id: str,
        *,
        target_lang: str,
        language_name: str,
        model: str,
        markdown: str,
        html: str,
        document: Document,
    ) -> TranslationSummary:
        self.get_document_record(document_id)
        translation_id = uuid.uuid4().hex
        now = _now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO translations (
                    id, document_id, target_lang, language_name, model,
                    markdown, html, document_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    translation_id,
                    document_id,
                    target_lang,
                    language_name,
                    model,
                    markdown,
                    html,
                    document.model_dump_json(),
                    now,
                ),
            )
        return TranslationSummary(
            id=translation_id,
            document_id=document_id,
            target_lang=target_lang,
            language_name=language_name,
            model=model,
            created_at=now,
        )

    def list_translations(self, document_id: str) -> list[TranslationSummary]:
        self.get_document_record(document_id)
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, document_id, target_lang, language_name, model, created_at
                FROM translations
                WHERE document_id = ?
                ORDER BY created_at DESC, rowid DESC
                """,
                (document_id,),
            ).fetchall()
        return [
            TranslationSummary(
                id=row["id"],
                document_id=row["document_id"],
                target_lang=row["target_lang"],
                language_name=row["language_name"],
                model=row["model"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def delete_translation(self, document_id: str, translation_id: str) -> None:
        self.get_document_record(document_id)
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM translations WHERE id = ? AND document_id = ?",
                (translation_id, document_id),
            )
        if cursor.rowcount == 0:
            raise TranslationNotFoundError(f"Translation {translation_id!r} was not found.")

    def get_translation(self, document_id: str, translation_id: str) -> StoredTranslation:
        self.get_document_record(document_id)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM translations WHERE id = ? AND document_id = ?",
                (translation_id, document_id),
            ).fetchone()
        if row is None:
            raise TranslationNotFoundError(f"Translation {translation_id!r} was not found.")
        return StoredTranslation(
            id=row["id"],
            document_id=row["document_id"],
            target_lang=row["target_lang"],
            language_name=row["language_name"],
            model=row["model"],
            created_at=row["created_at"],
            markdown=row["markdown"],
            html=row["html"],
            document=Document.model_validate_json(row["document_json"]),
        )

    def get_cached_translations(self, keys: list[str]) -> dict[str, str]:
        """Return cached translation text for the requested content-addressed keys."""
        unique = list(dict.fromkeys(keys))
        found: dict[str, str] = {}
        with self._connect() as connection:
            for offset in range(0, len(unique), 500):
                chunk = unique[offset : offset + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows = connection.execute(
                    f"SELECT key, translated FROM translation_cache WHERE key IN ({placeholders})",
                    chunk,
                ).fetchall()
                for row in rows:
                    found[row["key"]] = row["translated"]
        return found

    def put_cached_translations(self, entries: dict[str, str]) -> None:
        """Persist completed batch translations so interrupted runs can resume cheaply."""
        if not entries:
            return
        now = _now()
        rows = list(entries.items())
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                for offset in range(0, len(rows), 500):
                    chunk = rows[offset : offset + 500]
                    connection.executemany(
                        """
                        INSERT INTO translation_cache (key, translated, created_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(key) DO UPDATE SET translated = excluded.translated, created_at = excluded.created_at
                        """,
                        [(key, value, now) for key, value in chunk],
                    )
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise

    # ----------------------------------------------------------------------- cache

    def get_cache(self, key: str) -> Any | None:
        with self._connect() as connection:
            row = connection.execute("SELECT value FROM ai_cache WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        try:
            return json.loads(row["value"])
        except Exception:
            return None

    def set_cache(self, key: str, value: Any) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO ai_cache (key, value, created_at) VALUES (?, ?, ?)",
                (key, json.dumps(value, ensure_ascii=False, default=str), _now()),
            )
