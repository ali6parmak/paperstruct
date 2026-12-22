"""PDF rasterisation and image cropping via PDFium (pypdfium2)."""

from __future__ import annotations

from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image

from paperstruct.geometry import BBox


def render_page(path: str | Path, page_number: int, *, dpi: int = 144) -> Image.Image:
    """Render one 1-based PDF page at ``dpi`` as an RGB PIL image."""
    pdf = pdfium.PdfDocument(str(path))
    try:
        if page_number < 1 or page_number > len(pdf):
            raise IndexError(f"page {page_number} out of range 1..{len(pdf)}")
        page = pdf[page_number - 1]
        try:
            bitmap = page.render(scale=dpi / 72.0)  # pyright: ignore[reportArgumentType]
            try:
                return bitmap.to_pil().convert("RGB")
            finally:
                bitmap.close()
        finally:
            page.close()
    finally:
        pdf.close()


def page_count(path: str | Path) -> int:
    pdf = pdfium.PdfDocument(str(path))
    try:
        return len(pdf)
    finally:
        pdf.close()


def image_to_png_bytes(image: Image.Image, *, optimize: bool = True) -> bytes:
    import io

    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=optimize)
    return buffer.getvalue()


def image_to_jpeg_bytes(image: Image.Image, *, quality: int = 88) -> bytes:
    import io

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, optimize=True)
    return buffer.getvalue()


def crop_bbox(image: Image.Image, box: BBox, page_width: float, page_height: float) -> Image.Image:
    """Crop a page-space bbox (points) from a rendered page image."""
    sx = image.width / page_width
    sy = image.height / page_height
    left = max(0, round(box.x0 * sx))
    top = max(0, round(box.y0 * sy))
    right = min(image.width, round(box.x1 * sx))
    bottom = min(image.height, round(box.y1 * sy))
    if right <= left + 1 or bottom <= top + 1:
        return Image.new("RGB", (1, 1), "white")
    return image.crop((left, top, right, bottom))
