"""Optional table structure recognition via RapidTable (SLANet-Plus ONNX).

The layout model detects table regions; this optional model reconstructs cell
structure and HTML for scanned or otherwise undetected tables. Models are
downloaded lazily into Paperstruct's cache and checksum verified.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from paperstruct.config import Settings
from paperstruct.errors import ModelUnavailableError
from paperstruct.ocr import build_ocr_params, resolve_ocr_language
from paperstruct.tables import table_html_to_text

logger = logging.getLogger(__name__)

TABLE_MODEL_NAME = "slanet-plus"
TABLE_MODEL_FILENAME = "slanet-plus.onnx"
TABLE_MODEL_URL = (
    "https://www.modelscope.cn/models/RapidAI/RapidTable/resolve/v2.0.0/slanet-plus.onnx"
)
TABLE_MODEL_SHA256 = "d57a942af6a2f57d6a4a0372573c696a2379bf5857c45e2ac69993f3b334514b"

_DOWNLOAD_LOCK = threading.Lock()
_ENGINE_LOCK = threading.Lock()
_ENGINES: dict[tuple[str, str, int, bool], tuple[Any, threading.Lock]] = {}


def table_model_available() -> bool:
    try:
        from rapid_table import RapidTable  # noqa: F401
    except Exception:
        return False
    return True


def table_model_dir(settings: Settings) -> Path:
    return settings.model_dir / "rapid-table"


def table_model_path(settings: Settings) -> Path:
    return table_model_dir(settings) / TABLE_MODEL_FILENAME


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def table_model_cached(settings: Settings) -> bool:
    path = table_model_path(settings)
    return path.exists() and path.stat().st_size > 1_000_000


def ensure_table_model(settings: Settings, *, force: bool = False) -> Path:
    """Download and verify the SLANet-Plus ONNX model into the user cache."""
    if not table_model_available():
        raise ModelUnavailableError(
            "Table structure recognition is not installed. Run `uv sync --extra tables` to enable it."
        )
    target = table_model_path(settings)
    with _DOWNLOAD_LOCK:
        if target.exists() and not force:
            if _sha256(target) == TABLE_MODEL_SHA256:
                return target
            logger.warning("Cached table model checksum mismatch; downloading again")
            target.unlink(missing_ok=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(target.suffix + ".part")
        try:
            with httpx.stream("GET", TABLE_MODEL_URL, follow_redirects=True, timeout=120.0) as response:
                response.raise_for_status()
                with part.open("wb") as handle:
                    for chunk in response.iter_bytes(1024 * 1024):
                        handle.write(chunk)
        except Exception as exc:
            part.unlink(missing_ok=True)
            raise ModelUnavailableError(
                f"Could not download table model {TABLE_MODEL_NAME}: {exc}. "
                "Run `paperstruct models download table-model` with network access."
            ) from exc
        if not part.exists() or _sha256(part) != TABLE_MODEL_SHA256:
            part.unlink(missing_ok=True)
            raise ModelUnavailableError(
                "Downloaded table model failed checksum verification."
            )
        part.replace(target)
        return target


def normalize_table_prediction(raw: str | None) -> str:
    """Clean a RapidTable HTML prediction and promote the first row to a header."""
    if not raw:
        return ""
    from paperstruct.convert import sanitize_table_html

    table = sanitize_table_html(raw)
    if not table or "<tr" not in table.lower():
        return ""
    if "<thead" in table.lower():
        return table
    match = re.search(r"(<table\b[^>]*>)(.*?)(</table>)", table, flags=re.IGNORECASE | re.DOTALL)
    if match is None:
        return table
    opening, inner, closing = match.group(1), match.group(2), match.group(3)
    rows = re.findall(r"<tr\b[^>]*>.*?</tr\s*>", inner, flags=re.IGNORECASE | re.DOTALL)
    rows = [row for row in rows if table_html_to_text(row).strip()]
    if not rows:
        return ""
    first = re.sub(r"<td\b", "<th", rows[0], flags=re.IGNORECASE)
    first = re.sub(r"</td\s*>", "</th>", first, flags=re.IGNORECASE)
    parts = [opening, "<thead>", first, "</thead>"]
    if rows[1:]:
        parts.extend(["<tbody>", *rows[1:], "</tbody>"])
    parts.append(closing)
    return "".join(parts)


def _uses_cuda(settings: Settings) -> bool:
    if settings.device == "cpu":
        return False
    try:
        import onnxruntime as ort

        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def _get_engine(settings: Settings, language: str) -> tuple[Any, threading.Lock]:
    _raw, rec_route, use_v4 = resolve_ocr_language(language)
    threads = settings.onnx_threads or 4
    use_cuda = _uses_cuda(settings)
    path = ensure_table_model(settings)
    key = (str(path), rec_route, threads, use_cuda)
    with _ENGINE_LOCK:
        slot = _ENGINES.get(key)
        if slot is not None:
            return slot
        try:
            from rapid_table import ModelType, RapidTable, RapidTableInput
        except Exception as exc:
            raise ModelUnavailableError(
                f"Table structure recognition is unavailable: {exc}. "
                "Install it with `uv sync --extra tables`."
            ) from exc
        ocr_params = build_ocr_params(
            rec_route,
            use_v4=use_v4,
            threads=threads,
            model_root_dir=settings.model_dir / "rapidocr",
        )
        engine_cfg = {
            "onnxruntime.intra_op_num_threads": threads,
            "onnxruntime.inter_op_num_threads": 1,
            "onnxruntime.use_cuda": use_cuda,
        }
        try:
            engine = RapidTable(
                RapidTableInput(
                    model_type=ModelType.SLANETPLUS,
                    model_dir_or_path=str(path),
                    use_ocr=True,
                    ocr_params=ocr_params,
                    engine_cfg=engine_cfg,
                )
            )
        except Exception as exc:
            raise ModelUnavailableError(f"Could not load table model: {exc}") from exc
        slot = (engine, threading.Lock())
        _ENGINES[key] = slot
        return slot


def recognize_table(
    image: Image.Image,
    settings: Settings,
    *,
    language: str = "auto",
) -> str | None:
    """Recognize one table crop into normalized HTML, or None when unavailable/failed."""
    if not table_model_available():
        return None
    engine, lock = _get_engine(settings, language)
    try:
        with lock:
            output = engine(image.convert("RGB"))
    except ModelUnavailableError:
        raise
    except Exception as exc:
        logger.warning("Table model inference failed: %s", exc)
        return None
    htmls = getattr(output, "pred_htmls", None) or []
    if not htmls:
        return None
    normalized = normalize_table_prediction(str(htmls[0]))
    if not normalized or not table_html_to_text(normalized).strip():
        return None
    return normalized


def clear_table_engine_cache() -> None:
    with _ENGINE_LOCK:
        _ENGINES.clear()
