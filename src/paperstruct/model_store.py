"""Model cache management. Nothing here runs at import time."""

from __future__ import annotations

import hashlib
import logging
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

from paperstruct.config import Settings
from paperstruct.errors import ModelUnavailableError

logger = logging.getLogger(__name__)

_LAYOUT_DOWNLOAD_LOCK = threading.Lock()


@dataclass(slots=True)
class ModelInfo:
    name: str
    kind: str
    repo_id: str | None
    filename: str | None
    path: str | None
    cached: bool
    size_bytes: int
    license: str
    description: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_layout_model(settings: Settings, *, force: bool = False) -> Path:
    """Return the local PP-DocLayoutV4 ONNX path, downloading it once if needed."""
    target = settings.layout_model_path
    with _LAYOUT_DOWNLOAD_LOCK:
        if target.exists() and not force and target.stat().st_size > 100_000_000:
            if not settings.layout_model_sha256 or sha256_file(target) == settings.layout_model_sha256:
                return target
            logger.warning("Cached layout model checksum mismatch; downloading again")
            target.unlink(missing_ok=True)
        try:
            from huggingface_hub import hf_hub_download
        except Exception as exc:  # pragma: no cover - dependency is required
            raise ModelUnavailableError(f"huggingface-hub is not available: {exc}") from exc
        settings.layout_model_dir.mkdir(parents=True, exist_ok=True)
        try:
            downloaded = Path(
                hf_hub_download(
                    repo_id=settings.layout_model_repo,
                    filename=settings.layout_model_file,
                    local_dir=str(settings.layout_model_dir),
                )
            )
        except Exception as exc:
            raise ModelUnavailableError(
                f"Could not download layout model {settings.layout_model_repo}/{settings.layout_model_file}: {exc}. "
                "Run `paperstruct models download` with network access, or use `--layout heuristic`."
            ) from exc
        if not downloaded.exists():
            raise ModelUnavailableError("Layout model download did not produce a file.")
        if settings.layout_model_sha256:
            actual = sha256_file(downloaded)
            if actual != settings.layout_model_sha256:
                downloaded.unlink(missing_ok=True)
                raise ModelUnavailableError(
                    "Downloaded layout model failed checksum verification "
                    f"(expected {settings.layout_model_sha256[:12]}…, got {actual[:12]}…)."
                )
        return downloaded


def layout_model_info(settings: Settings) -> ModelInfo:
    path = settings.layout_model_path
    cached = path.exists() and path.stat().st_size > 100_000_000
    return ModelInfo(
        name="pp-doclayout-v4",
        kind="layout",
        repo_id=settings.layout_model_repo,
        filename=settings.layout_model_file,
        path=str(path),
        cached=cached,
        size_bytes=path.stat().st_size if path.exists() else 0,
        license="Apache-2.0 code; PaddlePaddle model terms",
        description="PP-DocLayoutV4 ONNX: 25 layout classes, boxes and model-native reading order (800×800).",
    )


def list_models(settings: Settings) -> list[ModelInfo]:
    ocr_dir = settings.model_dir / "rapidocr"
    ocr_files = [p for p in ocr_dir.glob("*") if p.is_file()] if ocr_dir.exists() else []
    ocr_size = sum(p.stat().st_size for p in ocr_files)
    try:
        from importlib.metadata import version as package_version

        rapidocr_version = package_version("rapidocr")
    except Exception:
        rapidocr_version = "installed"
    try:
        import rapid_latex_ocr  # noqa: F401

        formula_cached = True
        formula_description = "RapidLaTeXOCR (ONNX) available for formula segments."
    except Exception:
        formula_cached = False
        formula_description = "Optional extra: `uv sync --extra formula`."
    from paperstruct.table_models import (
        TABLE_MODEL_FILENAME,
        table_model_available,
        table_model_cached,
        table_model_path,
    )

    table_installed = table_model_available()
    table_path = table_model_path(settings)
    table_cached = table_installed and table_model_cached(settings)
    table_description = (
        "SLANet-Plus ONNX table structure recognition for scanned/complex tables."
        if table_installed
        else "Optional extra: `uv sync --extra tables`."
    )
    return [
        layout_model_info(settings),
        ModelInfo(
            name="heuristic",
            kind="layout",
            repo_id=None,
            filename=None,
            path=None,
            cached=True,
            size_bytes=0,
            license="Paperstruct (Apache-2.0)",
            description="Offline fallback using PDF text styles, coordinates and table geometry. No model download.",
        ),
        ModelInfo(
            name=f"rapidocr-{rapidocr_version}",
            kind="ocr",
            repo_id="RapidAI/RapidOCR",
            filename=None,
            path=str(ocr_dir),
            cached=bool(ocr_files),
            size_bytes=ocr_size,
            license="Apache-2.0",
            description="PP-OCRv5 ONNX detection/recognition, language-routed. Models cache under the user model directory on first use.",
        ),
        ModelInfo(
            name="rapid-latex-ocr",
            kind="formula",
            repo_id="RapidAI/RapidLatexOCR",
            filename=None,
            path=None,
            cached=formula_cached,
            size_bytes=0,
            license="Apache-2.0 / MIT",
            description=formula_description,
        ),
        ModelInfo(
            name="slanet-plus",
            kind="table",
            repo_id="RapidAI/RapidTable",
            filename=TABLE_MODEL_FILENAME,
            path=str(table_path),
            cached=table_cached,
            size_bytes=table_path.stat().st_size if table_path.exists() else 0,
            license="Apache-2.0 (RapidTable); PaddleX SLANet-Plus model terms",
            description=table_description,
        ),
    ]
