"""Paperstruct: turn any PDF into structured, readable content."""

from __future__ import annotations

__version__ = "0.1.0"

from paperstruct.config import Settings, get_settings
from paperstruct.convert import ConversionResult, convert_document, convert_pdf
from paperstruct.pipeline import analyze_pdf
from paperstruct.schema import (
    SCHEMA_VERSION,
    AnalyzeOptions,
    ConvertFormat,
    ConvertOptions,
    Document,
    Page,
    Segment,
    SegmentType,
)

__all__ = [
    "SCHEMA_VERSION",
    "AnalyzeOptions",
    "ConversionResult",
    "ConvertFormat",
    "ConvertOptions",
    "Document",
    "Page",
    "Segment",
    "SegmentType",
    "Settings",
    "__version__",
    "analyze_pdf",
    "convert_document",
    "convert_pdf",
    "get_settings",
]
