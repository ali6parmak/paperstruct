"""Convert canonical Documents into clean Markdown, HTML, JSON or a zip bundle."""

from __future__ import annotations

import base64
import html
import io
import re
import zipfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote

from paperstruct.config import Settings, get_settings
from paperstruct.ingest import validate_pdf_file
from paperstruct.render import crop_bbox, render_page
from paperstruct.schema import (
    HEADING_TYPES,
    AnalyzeOptions,
    ConvertFormat,
    ConvertOptions,
    Document,
    Link,
    Segment,
    SegmentType,
)

# ---------------------------------------------------------------------------
# Output container


@dataclass(slots=True)
class ConversionResult:
    format: str
    content: str | bytes
    filename: str
    media_type: str
    assets: dict[str, bytes] = field(default_factory=dict)

    @property
    def content_bytes(self) -> bytes:
        return self.content if isinstance(self.content, bytes) else self.content.encode("utf-8")


@dataclass(slots=True)
class _Heading:
    segment_id: str
    text: str
    level: int
    anchor: str


@dataclass(slots=True)
class _PictureAsset:
    segment_id: str
    page: int
    rel_path: str | None
    data_uri: str | None
    has_image: bool


# ---------------------------------------------------------------------------
# Small pure helpers


def safe_stem(filename: str) -> str:
    stem = Path(filename).stem or "document"
    stem = re.sub(r"[^\w.\- ]+", "-", stem, flags=re.UNICODE).strip(" .-")
    stem = re.sub(r"\s+", "-", stem)
    return stem or "document"


def slugify(text: str, used: set[str]) -> str:
    base = re.sub(r"[^\w]+", "-", text.lower(), flags=re.UNICODE).strip("-")
    base = re.sub(r"-{2,}", "-", base) or "section"
    candidate = base
    index = 2
    while candidate in used:
        candidate = f"{base}-{index}"
        index += 1
    used.add(candidate)
    return candidate


def sanitize_url(url: str | None) -> str | None:
    if not url:
        return None
    cleaned = url.strip().replace("\r", "").replace("\n", "")
    if not cleaned:
        return None
    lowered = cleaned.lower()
    if lowered.startswith("#"):
        return cleaned
    if lowered.startswith(("http://", "https://", "mailto:", "tel:")):
        return cleaned
    return None


def _markdown_url(url: str) -> str:
    # Parentheses and whitespace break Markdown link targets unless escaped.
    return quote(url, safe=":/?#[]@!$&'*+,;=%-._~")


def _escape_markdown(text: str) -> str:
    escaped = re.sub(r"([\\`*_\[\]<>])", r"\\\1", text)
    escaped = re.sub(r"(?m)^(#{1,6})(\s)", r"\\\1\2", escaped)
    escaped = re.sub(r"(?m)^([-+])(\s)", r"\\\1\2", escaped)
    return escaped


def _escape_html(text: str) -> str:
    return html.escape(text, quote=False)


def _escape_attr(text: str) -> str:
    return html.escape(text, quote=True)


_ALLOWED_TABLE_TAGS = {"table", "thead", "tbody", "tfoot", "tr", "th", "td", "caption", "br"}
_SUPPRESS_TAGS = {"script", "style", "iframe", "object", "embed", "template", "svg", "math"}
_TABLE_ATTRS = {"colspan", "rowspan"}


class _SafeTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._suppress_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in _SUPPRESS_TAGS:
            self._suppress_depth += 1
            return
        if self._suppress_depth or tag not in _ALLOWED_TABLE_TAGS:
            return
        if tag == "br":
            self.parts.append("<br>")
            return
        filtered: list[str] = []
        if tag in {"th", "td"}:
            for key, value in attrs:
                key = key.lower()
                if key in _TABLE_ATTRS and value and value.isdigit():
                    number = max(1, min(100, int(value)))
                    filtered.append(f' {key}="{number}"')
        self.parts.append(f"<{tag}{''.join(filtered)}>")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _SUPPRESS_TAGS:
            if self._suppress_depth:
                self._suppress_depth -= 1
            return
        if self._suppress_depth or tag not in _ALLOWED_TABLE_TAGS or tag == "br":
            return
        self.parts.append(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        if not self._suppress_depth:
            self.parts.append(html.escape(data, quote=False))


def sanitize_table_html(raw: str | None) -> str:
    """Allow only structural table markup and numeric colspan/rowspan."""
    if not raw:
        return ""
    parser = _SafeTableParser()
    try:
        parser.feed(raw)
        parser.close()
    except Exception:
        return ""
    output = "".join(parser.parts).strip()
    return output if "<table" in output.lower() else ""


# ---------------------------------------------------------------------------
# Shared document planning


def _collect_headings(document: Document) -> tuple[list[_Heading], dict[str, str]]:
    headings: list[_Heading] = []
    anchors: dict[str, str] = {}
    used: set[str] = set()
    for page in document.pages:
        for segment in sorted(page.segments, key=lambda item: item.reading_order):
            if segment.type not in HEADING_TYPES:
                continue
            text = segment.text.strip()
            if not text:
                continue
            level = segment.level or (1 if segment.type is SegmentType.title else 2)
            anchor = slugify(text, used)
            headings.append(_Heading(segment.id, text, max(1, min(6, level)), anchor))
            anchors[segment.id] = anchor
    return headings, anchors


def _toc_entries(
    document: Document, headings: list[_Heading], *, toc_requested: bool
) -> list[_Heading]:
    if not toc_requested:
        return []
    if headings:
        return headings
    return [
        _Heading(
            segment_id="",
            text=entry.title,
            level=max(1, min(6, entry.level)),
            anchor=f"page-{entry.page}",
        )
        for entry in document.toc
    ]


def _has_internal_links(document: Document) -> bool:
    return any(
        link.target_page is not None
        for page in document.pages
        for segment in page.segments
        for link in segment.links
    )


def _resolve_link_href(link: Link) -> str | None:
    if link.uri:
        sanitized = sanitize_url(link.uri)
        if sanitized:
            return sanitized
    if link.target_page is not None:
        return f"#page-{link.target_page}"
    return None


def _valid_links(text: str, links: list[Link]) -> list[tuple[int, int, str]]:
    valid: list[tuple[int, int, str]] = []
    for link in sorted(links, key=lambda item: (item.start, item.end)):
        if link.start < 0 or link.end > len(text) or link.end <= link.start:
            continue
        href = _resolve_link_href(link)
        if not href:
            continue
        if valid and link.start < valid[-1][1]:
            continue
        valid.append((link.start, link.end, href))
    return valid


def _render_markdown_text(text: str, links: list[Link]) -> str:
    valid = _valid_links(text, links)
    if not valid:
        return _escape_markdown(text)
    parts: list[str] = []
    cursor = 0
    for start, end, href in valid:
        parts.append(_escape_markdown(text[cursor:start]))
        label = _escape_markdown(text[start:end])
        parts.append(f"[{label}]({_markdown_url(href)})")
        cursor = end
    parts.append(_escape_markdown(text[cursor:]))
    return "".join(parts)


def _render_html_text(text: str, links: list[Link]) -> str:
    valid = _valid_links(text, links)
    if not valid:
        return _escape_html(text).replace("\n", "<br>\n")
    parts: list[str] = []
    cursor = 0
    for start, end, href in valid:
        parts.append(_escape_html(text[cursor:start]).replace("\n", "<br>\n"))
        label = _escape_html(text[start:end])
        parts.append(f'<a href="{_escape_attr(href)}">{label}</a>')
        cursor = end
    parts.append(_escape_html(text[cursor:]).replace("\n", "<br>\n"))
    return "".join(parts)


# ---------------------------------------------------------------------------
# Image extraction


def _build_picture_assets(
    document: Document,
    pdf_path: str | Path | None,
    options: ConvertOptions,
) -> tuple[dict[str, _PictureAsset], dict[str, bytes]]:
    picture_segments: dict[int, list[Segment]] = {}
    for page in document.pages:
        for segment in sorted(page.segments, key=lambda item: item.reading_order):
            if segment.type is SegmentType.picture and segment.bbox.area > 0:
                picture_segments.setdefault(page.number, []).append(segment)
    assets: dict[str, bytes] = {}
    result: dict[str, _PictureAsset] = {}
    if not picture_segments:
        return result, assets

    pages_by_number = {page.number: page for page in document.pages}
    pdf: str | None = None
    if pdf_path is not None:
        path = Path(pdf_path)
        try:
            validate_pdf_file(path)
            pdf = str(path)
        except Exception:
            pdf = None

    for page_number, segments in picture_segments.items():
        page = pages_by_number.get(page_number)
        if page is None:
            continue
        rendered = None
        if pdf is not None:
            try:
                rendered = render_page(pdf, page_number, dpi=options.image_dpi)
            except Exception:
                rendered = None
        for index, segment in enumerate(segments, start=1):
            rel_path = f"_pictures/figure-p{page_number}-{index}.png"
            if rendered is None:
                result[segment.id] = _PictureAsset(segment.id, page_number, None, None, False)
                continue
            try:
                crop = crop_bbox(rendered, segment.bbox, page.width, page.height)
                buffer = io.BytesIO()
                crop.save(buffer, format="PNG", optimize=True)
                data = buffer.getvalue()
            except Exception:
                result[segment.id] = _PictureAsset(segment.id, page_number, None, None, False)
                continue
            if options.embed_images:
                data_uri = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
                result[segment.id] = _PictureAsset(segment.id, page_number, None, data_uri, True)
            else:
                assets[rel_path] = data
                result[segment.id] = _PictureAsset(segment.id, page_number, rel_path, None, True)
    return result, assets


# ---------------------------------------------------------------------------
# Markdown


def _markdown_toc(entries: list[_Heading]) -> str:
    if not entries:
        return ""
    base = min(entry.level for entry in entries)
    lines = ["## Contents", ""]
    for entry in entries:
        indent = "  " * max(0, entry.level - base)
        lines.append(f"{indent}- [{_escape_markdown(entry.text)}](#{entry.anchor})")
    return "\n".join(lines)


def render_markdown(
    document: Document,
    *,
    options: ConvertOptions | None = None,
    pdf_path: str | Path | None = None,
    assets_map: dict[str, _PictureAsset] | None = None,
    asset_files: dict[str, bytes] | None = None,
) -> tuple[str, dict[str, bytes]]:
    opts = options or ConvertOptions(format=ConvertFormat.markdown)
    headings, anchors = _collect_headings(document)
    toc_entries = _toc_entries(document, headings, toc_requested=opts.toc)
    pictures, generated_assets = (
        (assets_map, asset_files)
        if assets_map is not None and asset_files is not None
        else _build_picture_assets(document, pdf_path, opts)
    )
    include_page_anchors = _has_internal_links(document) or (
        opts.toc and not headings and bool(document.toc)
    )

    blocks: list[str] = []
    if opts.toc and toc_entries:
        toc_text = _markdown_toc(toc_entries)
        if toc_text:
            blocks.append(toc_text)

    for page_index, page in enumerate(document.pages):
        page_blocks: list[str] = []
        pending_list: list[str] = []
        if include_page_anchors:
            page_blocks.append(f'<a id="page-{page.number}"></a>')
        for segment in sorted(page.segments, key=lambda item: item.reading_order):
            if segment.type in {SegmentType.page_header, SegmentType.page_footer} and not opts.include_page_furniture:
                continue
            text = segment.text.strip()
            html_table = sanitize_table_html(segment.html) if segment.type is SegmentType.table else ""
            latex = (segment.latex or "").strip()
            if segment.type is SegmentType.list_item and text:
                rendered = _render_markdown_text(text, segment.links)
                lines = rendered.splitlines() or [rendered]
                pending_list.append("- " + "\n  ".join(lines))
                continue
            if pending_list:
                page_blocks.append("\n".join(pending_list))
                pending_list = []
            if segment.type in HEADING_TYPES and text:
                level = max(1, min(6, segment.level or (1 if segment.type is SegmentType.title else 2)))
                if opts.toc and segment.id in anchors:
                    page_blocks.append(f'<a id="{anchors[segment.id]}"></a>')
                heading_text = _render_markdown_text(text, segment.links)
                page_blocks.append(f"{'#' * level} {heading_text}")
            elif segment.type is SegmentType.table:
                if html_table:
                    page_blocks.append(html_table)
                elif text:
                    fence = _fence_for(text)
                    page_blocks.append(f"{fence}text\n{text}\n{fence}")
            elif segment.type is SegmentType.formula:
                if latex:
                    page_blocks.append(f"$$\n{latex}\n$$")
                elif text:
                    page_blocks.append(_render_markdown_text(text, segment.links))
            elif segment.type is SegmentType.picture:
                asset = pictures.get(segment.id)
                alt = f"Figure on page {page.number}"
                if asset and asset.has_image and (asset.data_uri or asset.rel_path):
                    src = asset.data_uri or asset.rel_path
                    page_blocks.append(f"![{alt}]({src})")
                else:
                    page_blocks.append(f"*[{alt}]*")
            elif segment.type is SegmentType.code and text:
                fence = _fence_for(text)
                page_blocks.append(f"{fence}\n{text}\n{fence}")
            elif segment.type is SegmentType.footnote and text:
                rendered = _render_markdown_text(text, segment.links)
                page_blocks.append("\n".join(f"> {line}" for line in rendered.splitlines()))
            elif segment.type is SegmentType.caption and text:
                page_blocks.append(f"*{_render_markdown_text(text, segment.links)}*")
            elif text:
                page_blocks.append(_render_markdown_text(text, segment.links))
        if pending_list:
            page_blocks.append("\n".join(pending_list))
        if page_blocks:
            blocks.append("\n\n".join(page_blocks))
        if page_index < len(document.pages) - 1 and blocks:
            blocks.append("---")

    output = "\n\n".join(block for block in blocks if block.strip()).strip() + "\n"
    return output, generated_assets


def _fence_for(text: str) -> str:
    longest = max((len(match.group(0)) for match in re.finditer(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


# ---------------------------------------------------------------------------
# HTML


_DOCUMENT_CSS = """
:root { color-scheme: light dark; --ink:#1c1b18; --muted:#66625a; --rule:#dedad0; --paper:#fffdf8; --bg:#f4f1ea; --accent:#2457d6; }
@media (prefers-color-scheme: dark) { :root { --ink:#eceae4; --muted:#a8a399; --rule:#35322d; --paper:#171614; --bg:#0f0e0d; --accent:#8ab0ff; } }
* { box-sizing: border-box; }
html { background: var(--bg); }
body { margin:0; color:var(--ink); background:var(--bg); font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif; line-height:1.62; }
.document { max-width: 820px; margin: 0 auto; padding: 56px 28px 96px; background: var(--paper); min-height:100vh; box-shadow: 0 0 60px rgba(0,0,0,.06); }
.page + .page { margin-top: 64px; padding-top: 48px; border-top: 1px solid var(--rule); }
h1,h2,h3,h4,h5,h6 { font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; line-height:1.2; letter-spacing:-.015em; color:var(--ink); margin: 1.7em 0 .55em; }
h1 { font-size: 2.05rem; margin-top: .2em; } h2 { font-size:1.5rem; } h3 { font-size:1.2rem; }
p { margin: 0 0 1.05em; } a { color: var(--accent); text-decoration-thickness: 1px; text-underline-offset: 2px; }
.toc { font-family: ui-sans-serif, system-ui, sans-serif; font-size: .92rem; margin: 0 0 44px; padding: 20px 24px; border:1px solid var(--rule); border-radius: 10px; background: color-mix(in srgb, var(--paper) 82%, var(--bg)); }
.toc h2 { margin: 0 0 8px; font-size: .8rem; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); }
.toc ul { list-style: none; margin: 0; padding-left: 14px; }
.toc > ul { padding-left: 0; }
.toc li { margin: 4px 0; } .toc a { color: var(--ink); text-decoration: none; } .toc a:hover { color: var(--accent); }
.table-wrap { overflow-x: auto; margin: 1.4em 0; }
table { border-collapse: collapse; width: 100%; font-family: ui-sans-serif, system-ui, sans-serif; font-size: .9rem; }
th, td { border: 1px solid var(--rule); padding: 8px 11px; text-align: left; vertical-align: top; }
th { background: color-mix(in srgb, var(--bg) 70%, var(--paper)); font-weight: 600; }
figure.picture { margin: 1.6em 0; text-align:center; } figure.picture img { max-width: 100%; height:auto; border-radius: 4px; }
figure.picture.missing { color: var(--muted); font-size:.85rem; border:1px dashed var(--rule); padding: 18px; font-family: ui-sans-serif, system-ui, sans-serif; }
.formula { margin: 1.2em 0; padding: 12px 16px; overflow-x:auto; font-family: "Latin Modern Math", "STIX Two Math", ui-monospace, monospace; font-size: .95rem; text-align:center; background: color-mix(in srgb, var(--bg) 55%, var(--paper)); border-radius: 6px; }
pre { background: color-mix(in srgb, var(--bg) 68%, var(--paper)); padding: 14px 16px; border-radius: 8px; overflow-x:auto; font-size:.85rem; line-height:1.5; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
blockquote { margin: 1em 0; padding: 2px 0 2px 18px; border-left: 3px solid var(--rule); color: var(--muted); font-size:.93rem; }
.caption { font-size: .9rem; color: var(--muted); }
@media print { body { background:#fff; } .document { box-shadow:none; padding: 0; max-width:none; } .page + .page { page-break-before: always; border-top:0; margin-top:0; padding-top:0; } }
"""


def _toc_nested_html(entries: list[_Heading]) -> str:
    if not entries:
        return ""
    base = min(entry.level for entry in entries)
    out = ['<nav class="toc" aria-label="Table of contents">', "<h2>Contents</h2>", '<ul>']
    current_level = base
    first = True
    for entry in entries:
        level = max(base, entry.level)
        if first:
            first = False
        elif level > current_level:
            out.append("<ul>" * (level - current_level))
        elif level < current_level:
            out.append("</li>")
            out.append("</ul></li>" * (current_level - level))
        else:
            out.append("</li>")
        out.append(f'<li><a href="#{_escape_attr(entry.anchor)}">{_escape_html(entry.text)}</a>')
        current_level = level
    out.append("</li>")
    if current_level > base:
        out.append("</ul></li>" * (current_level - base))
    out.extend(["</ul>", "</nav>"])
    return "".join(out)


def render_html(
    document: Document,
    *,
    options: ConvertOptions | None = None,
    pdf_path: str | Path | None = None,
    assets_map: dict[str, _PictureAsset] | None = None,
    asset_files: dict[str, bytes] | None = None,
) -> tuple[str, dict[str, bytes]]:
    opts = options or ConvertOptions(format=ConvertFormat.html)
    headings, anchors = _collect_headings(document)
    toc_entries = _toc_entries(document, headings, toc_requested=opts.toc)
    pictures, generated_assets = (
        (assets_map, asset_files)
        if assets_map is not None and asset_files is not None
        else _build_picture_assets(document, pdf_path, opts)
    )
    title = document.title or safe_stem(document.filename)
    body: list[str] = []
    if opts.toc and toc_entries:
        body.append(_toc_nested_html(toc_entries))

    for page in document.pages:
        body.append(f'<section class="page" id="page-{page.number}">')
        for segment in sorted(page.segments, key=lambda item: item.reading_order):
            if segment.type in {SegmentType.page_header, SegmentType.page_footer} and not opts.include_page_furniture:
                continue
            text = segment.text.strip()
            if segment.type in HEADING_TYPES and text:
                level = max(1, min(6, segment.level or (1 if segment.type is SegmentType.title else 2)))
                anchor = anchors.get(segment.id, "")
                id_attr = f' id="{_escape_attr(anchor)}"' if anchor else ""
                body.append(f"<h{level}{id_attr}>{_render_html_text(text, segment.links)}</h{level}>")
            elif segment.type is SegmentType.table:
                table_html = sanitize_table_html(segment.html)
                if table_html:
                    body.append(f'<div class="table-wrap">{table_html}</div>')
                elif text:
                    body.append(f"<pre>{_escape_html(text)}</pre>")
            elif segment.type is SegmentType.formula:
                latex = (segment.latex or "").strip()
                if latex:
                    body.append(f'<div class="formula">\\[{_escape_html(latex)}\\]</div>')
                elif text:
                    body.append(f'<div class="formula">{_render_html_text(text, segment.links)}</div>')
            elif segment.type is SegmentType.picture:
                asset = pictures.get(segment.id)
                if asset and asset.has_image and (asset.data_uri or asset.rel_path):
                    src = asset.data_uri or asset.rel_path
                    body.append(
                        f'<figure class="picture"><img src="{_escape_attr(src or "")}" '
                        f'alt="Figure on page {page.number}" loading="lazy"></figure>'
                    )
                else:
                    body.append(
                        f'<figure class="picture missing"><span>Figure on page {page.number}</span></figure>'
                    )
            elif segment.type is SegmentType.code and text:
                body.append(f"<pre><code>{_escape_html(text)}</code></pre>")
            elif segment.type is SegmentType.caption and text:
                body.append(f'<p class="caption">{_render_html_text(text, segment.links)}</p>')
            elif text:
                body.append(f"<p>{_render_html_text(text, segment.links)}</p>")
        body.append("</section>")

    output = (
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{_escape_html(title)}</title>\n"
        f"<style>{_DOCUMENT_CSS}</style>\n</head>\n<body>\n"
        f'<main class="document">\n{chr(10).join(body)}\n</main>\n</body>\n</html>\n'
    )
    return output, generated_assets


# ---------------------------------------------------------------------------
# Zip and public entry points


def _zip_bytes(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(entries):
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, entries[name])
    return buffer.getvalue()


def convert_document(
    document: Document,
    options: ConvertOptions | None = None,
    *,
    pdf_path: str | Path | None = None,
) -> ConversionResult:
    """Convert ``document`` into markdown/HTML/JSON/zip without re-analysing."""
    opts = options or ConvertOptions()
    fmt = ConvertFormat(opts.format)
    stem = safe_stem(document.filename)

    if fmt is ConvertFormat.json:
        content = document.model_dump_json(indent=2)
        return ConversionResult(
            format=fmt.value,
            content=content,
            filename=f"{stem}.json",
            media_type="application/json",
        )

    if fmt is ConvertFormat.zip:
        md_opts = opts.model_copy(update={"format": ConvertFormat.markdown, "embed_images": False})
        html_opts = opts.model_copy(update={"format": ConvertFormat.html, "embed_images": False})
        assets, asset_files = _build_picture_assets(document, pdf_path, md_opts)
        markdown, _ = render_markdown(
            document, options=md_opts, pdf_path=pdf_path, assets_map=assets, asset_files=asset_files
        )
        html_output, _ = render_html(
            document, options=html_opts, pdf_path=pdf_path, assets_map=assets, asset_files=asset_files
        )
        entries: dict[str, bytes] = {
            f"{stem}.md": markdown.encode("utf-8"),
            f"{stem}.html": html_output.encode("utf-8"),
            f"{stem}.json": document.model_dump_json(indent=2).encode("utf-8"),
        }
        entries.update(asset_files)
        return ConversionResult(
            format=fmt.value,
            content=_zip_bytes(entries),
            filename=f"{stem}.zip",
            media_type="application/zip",
        )

    if fmt is ConvertFormat.html:
        html_output, assets = render_html(document, options=opts, pdf_path=pdf_path)
        return ConversionResult(
            format=fmt.value,
            content=html_output,
            filename=f"{stem}.html",
            media_type="text/html; charset=utf-8",
            assets=assets,
        )

    markdown, assets = render_markdown(document, options=opts, pdf_path=pdf_path)
    return ConversionResult(
        format=ConvertFormat.markdown.value,
        content=markdown,
        filename=f"{stem}.md",
        media_type="text/markdown; charset=utf-8",
        assets=assets,
    )


def convert_pdf(
    source: str | Path | bytes,
    options: ConvertOptions | None = None,
    *,
    analyze_options: AnalyzeOptions | None = None,
    settings: Settings | None = None,
    filename: str | None = None,
) -> ConversionResult:
    """Analyze a PDF and convert it in one call."""
    import tempfile

    from paperstruct.pipeline import analyze_pdf

    active_settings = settings or get_settings()
    active_analyze = analyze_options or AnalyzeOptions()
    active_convert = options or ConvertOptions()
    if isinstance(source, bytes):
        with tempfile.TemporaryDirectory(prefix="paperstruct-") as directory:
            name = filename or "document.pdf"
            path = Path(directory) / "source.pdf"
            path.write_bytes(source)
            doc = analyze_pdf(path, active_analyze, settings=active_settings, filename=name)
            return convert_document(doc, active_convert, pdf_path=path)
    path = Path(source)
    doc = analyze_pdf(path, active_analyze, settings=active_settings, filename=filename or path.name)
    return convert_document(doc, active_convert, pdf_path=path)


__all__ = [
    "ConversionResult",
    "convert_document",
    "convert_pdf",
    "render_html",
    "render_markdown",
    "safe_stem",
    "sanitize_table_html",
    "sanitize_url",
    "slugify",
]
