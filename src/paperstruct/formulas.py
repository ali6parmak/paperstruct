"""Optional formula -> LaTeX recognition (RapidLaTeXOCR, ONNX).

Enabled when the optional ``formula`` extra is installed. Models are cached in
Paperstruct's cache directory and downloaded lazily on first use.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from pathlib import Path
from typing import Any

from PIL import Image

from paperstruct.config import Settings
from paperstruct.errors import ModelUnavailableError

logger = logging.getLogger(__name__)

_FORMULA_RELEASE = "https://github.com/RapidAI/RapidLaTeXOCR/releases/download/v0.0.0"
_FORMULA_FILES: dict[str, tuple[str, str]] = {
    "image_resizer.onnx": (
        "e0b075c39700f64d50400f39c8fc186bbb3b5d84d31864008313f376603aca9d",
        "38967751",
    ),
    "encoder.onnx": (
        "01bf5dc25539ca0cd5b1bd29296ea495977a6ba5f629dc4178277809d26e5e7d",
        "89008136",
    ),
    "decoder.onnx": (
        "bd695497bf1b22279b7626f5916c79226e1e244c84355f8da7edfd2d921d0072",
        "50952726",
    ),
    "tokenizer.json": (
        "1dc27b18d6a518d0d5ff3f4bb7bd98521fe80ad39e5b2a246d4109f1bb9d5019",
        "24174",
    ),
}
_DOWNLOAD_LOCK = threading.Lock()
_ENGINE_LOCK = threading.Lock()
_ENGINES: dict[str, tuple[Any, threading.Lock]] = {}


def formula_available() -> bool:
    try:
        # Import the class, not just the module: an uninstall can leave an empty
        # namespace directory that would otherwise look importable.
        from rapid_latex_ocr import LaTeXOCR  # noqa: F401
    except Exception:
        return False
    return True


def formula_model_dir(settings: Settings) -> Path:
    return settings.model_dir / "rapid-latex-ocr"


def formula_models_cached(settings: Settings) -> bool:
    directory = formula_model_dir(settings)
    for name, (_, size) in _FORMULA_FILES.items():
        path = directory / name
        if not path.exists() or path.stat().st_size == 0:
            return False
        try:
            if path.stat().st_size != int(size) and name != "tokenizer.json":
                return False
        except OSError:
            return False
    return True


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_formula_models(settings: Settings) -> dict[str, Path]:
    if not formula_available():
        raise ModelUnavailableError(
            "Formula recognition is not installed. Run `uv sync --extra formula` to enable LaTeX output."
        )
    directory = formula_model_dir(settings)
    directory.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    with _DOWNLOAD_LOCK:
        for name, (expected_sha, _) in _FORMULA_FILES.items():
            target = directory / name
            if target.exists() and _sha256(target) == expected_sha:
                paths[name] = target
                continue
            import httpx

            url = f"{_FORMULA_RELEASE}/{name}"
            tmp = target.with_suffix(target.suffix + ".part")
            try:
                with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as response:
                    response.raise_for_status()
                    with tmp.open("wb") as handle:
                        for chunk in response.iter_bytes(1024 * 1024):
                            handle.write(chunk)
            except Exception as exc:
                tmp.unlink(missing_ok=True)
                raise ModelUnavailableError(
                    f"Could not download formula model {name}: {exc}. "
                    "Formula recognition will be skipped."
                ) from exc
            if _sha256(tmp) != expected_sha:
                tmp.unlink(missing_ok=True)
                raise ModelUnavailableError(f"Formula model {name} failed checksum verification.")
            tmp.replace(target)
            paths[name] = target
    return paths


def _get_engine(settings: Settings) -> Any:
    key = str(formula_model_dir(settings))
    with _ENGINE_LOCK:
        slot = _ENGINES.get(key)
        if slot is not None:
            return slot
        paths = ensure_formula_models(settings)
        try:
            from rapid_latex_ocr import LaTeXOCR
        except Exception as exc:
            raise ModelUnavailableError(f"Formula recognition is unavailable: {exc}") from exc
        try:
            engine = LaTeXOCR(
                image_resizer_path=str(paths["image_resizer.onnx"]),
                encoder_path=str(paths["encoder.onnx"]),
                decoder_path=str(paths["decoder.onnx"]),
                tokenizer_json=str(paths["tokenizer.json"]),
            )
        except Exception as exc:
            raise ModelUnavailableError(f"Could not load formula model: {exc}") from exc
        slot = (engine, threading.Lock())
        _ENGINES[key] = slot
        return slot


def recognize_formula(image: Image.Image, settings: Settings) -> str | None:
    """Return LaTeX for a cropped formula image, or ``None`` when unavailable."""
    if not formula_available():
        return None
    try:
        engine, lock = _get_engine(settings)
        rgb = image.convert("RGB")
        import numpy as np

        with lock:
            result = engine(np.asarray(rgb))
    except ModelUnavailableError:
        raise
    except Exception as exc:
        logger.warning("Formula recognition failed: %s", exc)
        return None
    latex: str | None = None
    if isinstance(result, tuple) and result:
        latex = str(result[0])
    elif isinstance(result, str):
        latex = result
    if not latex:
        return None
    latex = latex.strip().strip("$").strip()
    return latex or None


def clear_formula_cache() -> None:
    with _ENGINE_LOCK:
        _ENGINES.clear()
