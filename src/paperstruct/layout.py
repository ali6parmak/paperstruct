"""Layout detection backends.

Two implementations share one interface:

* ``PPDocLayoutV4Backend`` — the default neural layout model (ONNX Runtime).
* ``HeuristicBackend`` — offline fallback built from PDF text styles/geometry.

Both return ``LayoutBox`` objects in page points; postprocessing is shared.
"""

from __future__ import annotations

import logging
import os
import threading
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Protocol, cast

import numpy as np
from PIL import Image

from paperstruct.config import Settings
from paperstruct.errors import ModelUnavailableError
from paperstruct.geometry import BBox, bbox, clamp_bbox, contains_point, overlap_fraction, union
from paperstruct.ingest import PageData, Word
from paperstruct.model_store import ensure_layout_model
from paperstruct.schema import SegmentType
from paperstruct.text import (
    group_words_into_lines,
    is_list_marker,
    line_text,
    median_word_size,
    word_bbox,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class LayoutInput:
    page: PageData
    image: Image.Image | None = None


@dataclass(slots=True)
class LayoutBox:
    type: SegmentType
    raw_label: str
    bbox: BBox
    confidence: float | None = None
    order: int | None = None


class LayoutBackend(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def model_id(self) -> str | None: ...

    @property
    def device(self) -> str: ...

    def detect_batch(self, inputs: list[LayoutInput]) -> list[list[LayoutBox]]: ...


# ---------------------------------------------------------------------------
# PP-DocLayoutV4 (ONNX)

V4_LABELS = [
    "abstract",
    "algorithm",
    "aside_text",
    "chart",
    "content",
    "display_formula",
    "doc_title",
    "figure_title",
    "footer",
    "footer_image",
    "footnote",
    "formula_number",
    "header",
    "header_image",
    "image",
    "inline_formula",
    "number",
    "paragraph_title",
    "reference",
    "reference_content",
    "seal",
    "table",
    "text",
    "vertical_text",
    "vision_footnote",
]

V4_LABEL_MAP: dict[str, SegmentType] = {
    "abstract": SegmentType.text,
    "algorithm": SegmentType.code,
    "aside_text": SegmentType.text,
    "chart": SegmentType.picture,
    "content": SegmentType.text,
    "display_formula": SegmentType.formula,
    "doc_title": SegmentType.title,
    "figure_title": SegmentType.caption,
    "footer": SegmentType.page_footer,
    "footer_image": SegmentType.picture,
    "footnote": SegmentType.footnote,
    "formula_number": SegmentType.formula,
    "header": SegmentType.page_header,
    "header_image": SegmentType.picture,
    "image": SegmentType.picture,
    "inline_formula": SegmentType.formula,
    "number": SegmentType.text,
    "paragraph_title": SegmentType.section_header,
    "reference": SegmentType.text,
    "reference_content": SegmentType.text,
    "seal": SegmentType.picture,
    "table": SegmentType.table,
    "text": SegmentType.text,
    "vertical_text": SegmentType.text,
    "vision_footnote": SegmentType.footnote,
    # Forward-compatible labels from other DocLayNet-style taxonomies.
    "title": SegmentType.title,
    "section_header": SegmentType.section_header,
    "list_item": SegmentType.list_item,
    "picture": SegmentType.picture,
    "caption": SegmentType.caption,
    "formula": SegmentType.formula,
    "table_content": SegmentType.table,
    "code": SegmentType.code,
}

V4_INPUT_SIZE = 800
_V4_MEAN = np.array([0.0, 0.0, 0.0], dtype=np.float32)


def _find_cycle(graph: dict[int, list[int]], n: int) -> list[int] | None:
    seen = [False] * n
    stack = [False] * n

    def dfs(v: int, path: list[int]) -> list[int] | None:
        seen[v] = stack[v] = True
        path.append(v)
        for u in graph[v]:
            if not seen[u]:
                result = dfs(u, path)
                if result:
                    return result
            elif stack[u]:
                return path[path.index(u) :]
        path.pop()
        stack[v] = False
        return None

    for v in range(n):
        if not seen[v]:
            cycle = dfs(v, [])
            if cycle:
                return cycle
    return None


def _remove_cycles(n: int, edges: dict[tuple[int, int], float]) -> list[tuple[int, int]]:
    """Remove the weakest edge of detected cycles until the graph is a DAG."""
    edges = dict(edges)
    while True:
        graph: dict[int, list[int]] = defaultdict(list)
        for i, j in edges:
            graph[i].append(j)
        cycle = _find_cycle(graph, n)
        if not cycle:
            return list(edges)
        cycle_edges = [
            (i, j) for i, j in zip(cycle, cycle[1:] + cycle[:1], strict=True) if (i, j) in edges
        ]
        if not cycle_edges:
            return list(edges)
        weakest = min(cycle_edges, key=lambda edge: edges[edge])
        del edges[weakest]


def _reading_order(rel: np.ndarray, roor: np.ndarray) -> np.ndarray:
    """Decode pairwise relation + successor logits into a reading-order permutation."""
    n = rel.shape[0]
    if n <= 1:
        return np.zeros(n, np.int64)
    candidate = roor > 0
    np.fill_diagonal(candidate, False)
    dag = _remove_cycles(
        n,
        {(int(i), int(j)): float(roor[i, j]) for i, j in zip(*np.nonzero(candidate), strict=True)},
    )
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in dag:
        parent[find(i)] = find(j)
    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)

    a = np.exp(-np.abs(rel))
    score = np.where(rel >= 0, 1 / (1 + a), a / (1 + a))
    np.fill_diagonal(score, 0)
    votes = score.sum(0)
    sequences: list[tuple[float, list[int]]] = []
    for comp in comps.values():
        if len(comp) > 1:
            comp_set = set(comp)
            indeg: dict[int, int] = {c: 0 for c in comp}
            graph: dict[int, list[int]] = defaultdict(list)
            for i, j in dag:
                if i in comp_set and j in comp_set:
                    graph[i].append(j)
                    indeg[j] += 1
            candidates = sorted(c for c in comp if indeg[c] == 0)
            seq: list[int] = []
            while candidates:
                best = max(
                    candidates,
                    key=lambda c: (sum(score[c][o] for o in candidates if o != c), -c),
                )
                candidates.remove(best)
                seq.append(best)
                for u in graph[best]:
                    indeg[u] -= 1
                    if indeg[u] == 0:
                        candidates.append(u)
            seq = seq if len(seq) == len(comp) else comp
        else:
            seq = comp
        sequences.append((float(np.mean(votes[comp])), seq))
    position = np.zeros(n, np.int64)
    for rank, node in enumerate(v for _, seq in sorted(sequences, key=lambda item: item[0]) for v in seq):
        position[node] = rank
    return position


def _nms(cls: np.ndarray, scores: np.ndarray, boxes: np.ndarray, same: float = 0.6, diff: float = 0.98) -> np.ndarray:
    idx = list(np.argsort(-scores))
    keep: list[int] = []
    while idx:
        i = idx.pop(0)
        keep.append(i)
        if not idx:
            break
        b = boxes[idx]
        x1 = np.maximum(boxes[i, 0], b[:, 0])
        y1 = np.maximum(boxes[i, 1], b[:, 1])
        x2 = np.minimum(boxes[i, 2], b[:, 2])
        y2 = np.minimum(boxes[i, 3], b[:, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        iou = inter / (area_i + area_b - inter + 1e-9)
        idx = [j for j, value in zip(idx, iou, strict=True) if value <= (same if cls[j] == cls[i] else diff)]
    return np.array(keep, np.int64)


def _model_boxes(
    rows: np.ndarray,
    query_indices: np.ndarray,
    rel: np.ndarray,
    roor: np.ndarray,
    height: int,
    width: int,
) -> list[dict[str, object]]:
    """Adapted from omnidocai/PP-DocLayoutV4-ONNX (Apache-2.0), PaddleX V4 decode."""
    if len(rows) == 0:
        return []
    cls = rows[:, 0].astype(np.int64)
    scores = rows[:, 1]
    quad = rows[:, 2:10].reshape(-1, 4, 2) + np.array(
        [0.5 * width / V4_INPUT_SIZE, 0.5 * height / V4_INPUT_SIZE],
        np.float32,
    )
    boxes = np.concatenate([quad.min(1), quad.max(1)], 1)
    unique_q, inverse = np.unique(query_indices, return_inverse=True)
    order = _reading_order(rel, roor)[inverse] if len(unique_q) > 1 else np.zeros(len(rows), np.int64)
    keep = _nms(cls, scores, boxes)
    cls, scores, boxes, quad, order = cls[keep], scores[keep], boxes[keep], quad[keep], order[keep]
    if len(boxes) > 1 and 14 in set(cls.tolist()):  # official drop of a page-sized image box
        threshold = 0.82 if width > height else 0.93
        big = (cls == 14) & (
            (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) > threshold * width * height
        )
        if not big.all():
            cls, scores, boxes, quad, order = (
                cls[~big],
                scores[~big],
                boxes[~big],
                quad[~big],
                order[~big],
            )
    result: list[dict[str, object]] = []
    for i in np.argsort(order, kind="stable"):
        x1, y1, x2, y2 = boxes[i]
        result.append(
            {
                "class_id": int(cls[i]),
                "label": V4_LABELS[int(cls[i])] if int(cls[i]) < len(V4_LABELS) else "text",
                "score": float(scores[i]),
                "box": [
                    max(0, round(float(x1))),
                    max(0, round(float(y1))),
                    min(width, round(float(x2))),
                    min(height, round(float(y2))),
                ],
            }
        )
    return result


def _horizontal_overlap_ratio(a: BBox, b: BBox) -> float:
    overlap = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    return overlap / max(1e-6, min(a.width, b.width))


def _repair_vertical_order(boxes: list[LayoutBox]) -> list[LayoutBox]:
    """Fix obvious top-bottom inversions in model reading order.

    Pairwise order logits can tie for stacked headings; when two consecutive
    regions clearly overlap horizontally and one sits completely above the
    other, top-to-bottom is the only sensible order. Columns (no horizontal
    overlap) are left untouched.
    """
    for _ in range(len(boxes)):
        changed = False
        for index in range(len(boxes) - 1):
            first, second = boxes[index], boxes[index + 1]
            if (
                second.bbox.y1 <= first.bbox.y0 - 1.0
                and _horizontal_overlap_ratio(first.bbox, second.bbox) >= 0.5
            ):
                boxes[index], boxes[index + 1] = second, first
                changed = True
        if not changed:
            break
    for order, box in enumerate(boxes):
        box.order = order
    return boxes


def _decode_v4(outs: list[np.ndarray], k: int, height: int, width: int, threshold: float) -> list[dict[str, object]]:
    det, num, query_all, rel_all, roor_all = outs[:5]
    offset = int(np.sum(num[:k]))
    n = int(num[k])
    d = det[offset : offset + n]
    selected = np.flatnonzero((d[:, 1] > threshold) & (d[:, 0] > -1))
    if len(selected) == 0:
        return []
    queries = query_all[k][:n][selected]
    unique_q = np.unique(queries)
    # model_boxes expects rows and query indices filtered together.
    rows = d[selected]
    rel = rel_all[k][np.ix_(unique_q, unique_q)]
    roor = roor_all[k][np.ix_(unique_q, unique_q)]
    return _model_boxes(rows, queries, rel, roor, height, width)


class PPDocLayoutV4Backend:
    name = "pp-doclayout-v4"

    def __init__(self, settings: Settings) -> None:
        import onnxruntime as ort

        self.model_id = f"{settings.layout_model_repo}/{settings.layout_model_file}"
        self._threshold = settings.layout_confidence
        # The exported PP-DocLayoutV4 graph is batch-1 (internal reshapes are
        # fixed to batch 1), so pages are fed one at a time.
        self._batch_size = 1
        self._threads = settings.onnx_threads or min(8, os.cpu_count() or 4)
        model_path = ensure_layout_model(settings)

        providers = ort.get_available_providers()
        requested = settings.device
        if requested == "auto":
            device = "cuda" if "CUDAExecutionProvider" in providers else "cpu"
        else:
            device = requested
        if device == "cuda" and "CUDAExecutionProvider" not in providers:
            raise ModelUnavailableError(
                "CUDA was requested but onnxruntime has no CUDAExecutionProvider. "
                "Install onnxruntime-gpu or set PAPERSTRUCT_DEVICE=cpu."
            )
        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session_options.inter_op_num_threads = 1
        session_options.intra_op_num_threads = self._threads
        session_options.log_severity_level = 3
        provider_list: list[Any]
        if device == "cuda":
            provider_list = [
                ("CUDAExecutionProvider", {"device_id": 0}),
                "CPUExecutionProvider",
            ]
        else:
            provider_list = ["CPUExecutionProvider"]
        try:
            self._session = ort.InferenceSession(str(model_path), session_options, providers=provider_list)
        except Exception as exc:
            raise ModelUnavailableError(f"Could not load layout model: {exc}") from exc
        self._input_names = [item.name for item in self._session.get_inputs()]
        self.device = f"onnxruntime {ort.__version__} {self._session.get_providers()[0]}"

    @staticmethod
    def _preprocess(image: Image.Image) -> np.ndarray:
        import cv2

        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        small = cv2.resize(rgb, (V4_INPUT_SIZE, V4_INPUT_SIZE), interpolation=cv2.INTER_CUBIC)
        return small

    def detect_batch(self, inputs: list[LayoutInput]) -> list[list[LayoutBox]]:
        results: list[list[LayoutBox]] = []
        for start in range(0, len(inputs), self._batch_size):
            chunk = inputs[start : start + self._batch_size]
            prepared: list[np.ndarray] = []
            sizes: list[tuple[int, int]] = []
            for item in chunk:
                if item.image is None:
                    raise ModelUnavailableError("Layout model requires rendered page images.")
                prepared.append(self._preprocess(item.image))
                sizes.append((item.image.height, item.image.width))
            batch = np.stack(prepared, axis=0)
            tensor = np.ascontiguousarray(batch.transpose(0, 3, 1, 2)).astype(np.float32) * np.float32(1.0 / 255.0)
            feed = {
                "image": tensor,
                "im_shape": np.full((len(chunk), 2), float(V4_INPUT_SIZE), np.float32),
                "scale_factor": np.array(
                    [[V4_INPUT_SIZE / h, V4_INPUT_SIZE / w] for h, w in sizes], np.float32
                ),
            }
            feed = {name: feed[name] for name in self._input_names}
            try:
                raw_outputs = self._session.run(None, feed)
                outputs = [np.asarray(array) for array in raw_outputs]
            except Exception as excuse:
                raise ModelUnavailableError(f"Layout inference failed: {excuse}") from excuse
            for index, item in enumerate(chunk):
                detections = _decode_v4(outputs, index, sizes[index][0], sizes[index][1], self._threshold)
                image = item.image
                assert image is not None
                page = item.page
                boxes: list[LayoutBox] = []
                for detection in detections:
                    raw_label = str(detection["label"])
                    box_values = cast(list[float], detection["box"])
                    x1, y1, x2, y2 = (float(v) for v in box_values)
                    mapped = clamp_bbox(
                        bbox(
                            x1 * page.width / image.width,
                            y1 * page.height / image.height,
                            x2 * page.width / image.width,
                            y2 * page.height / image.height,
                        ),
                        page.width,
                        page.height,
                    )
                    if mapped.width < 1.0 or mapped.height < 1.0:
                        continue
                    boxes.append(
                        LayoutBox(
                            type=V4_LABEL_MAP.get(raw_label, SegmentType.other),
                            raw_label=raw_label,
                            bbox=mapped,
                            confidence=float(cast(float, detection["score"])),
                            order=None,
                        )
                    )
                results.append(_repair_vertical_order(boxes))
        return results


# ---------------------------------------------------------------------------
# Heuristic offline backend


class HeuristicBackend:
    """Geometry/style layout fallback for digital PDFs and OCR text lines."""

    name = "heuristic"
    model_id = None
    device = "cpu"

    def detect_batch(self, inputs: list[LayoutInput]) -> list[list[LayoutBox]]:
        return [self._detect_page(item.page) for item in inputs]

    def _detect_page(self, page: PageData) -> list[LayoutBox]:
        boxes: list[LayoutBox] = []
        table_boxes: list[BBox] = []
        for table in page.tables:
            table_boxes.append(table.bbox)
            boxes.append(
                LayoutBox(
                    type=SegmentType.table,
                    raw_label="pdf-table",
                    bbox=table.bbox,
                    confidence=None,
                    order=None,
                )
            )

        body_words: list[Word] = []
        for word in page.words:
            if any(
                overlap_fraction(word.bbox, tbox) >= 0.5
                or contains_point(tbox, (word.x0 + word.x1) / 2, (word.y0 + word.y1) / 2)
                for tbox in table_boxes
            ):
                continue
            body_words.append(word)
        if not body_words:
            return boxes

        lines = group_words_into_lines(body_words)
        line_sizes = [median_word_size(line) for line in lines]
        body_size = median_word_size(body_words, weighted=True)
        max_size = max(line_sizes) if line_sizes else body_size
        pending_kind: SegmentType | None = None
        pending_words: list[Word] = []
        pending_box: BBox | None = None

        def flush() -> None:
            nonlocal pending_kind, pending_words, pending_box
            if pending_kind is not None and pending_box is not None and pending_words:
                boxes.append(
                    LayoutBox(
                        type=pending_kind,
                        raw_label=f"heuristic:{pending_kind.value}",
                        bbox=pending_box,
                        confidence=None,
                        order=None,
                    )
                )
            pending_kind = None
            pending_words = []
            pending_box = None

        def append_line(kind: SegmentType, line: list[Word]) -> None:
            boxes.append(
                LayoutBox(
                    type=kind,
                    raw_label=f"heuristic:{kind.value}",
                    bbox=clamp_bbox(word_bbox(line), page.width, page.height),
                    confidence=None,
                    order=None,
                )
            )

        for line in lines:
            text = line_text(line).strip()
            if not text:
                continue
            box = clamp_bbox(word_bbox(line), page.width, page.height)
            size = median_word_size(line)
            bold = any("bold" in word.fontname.lower() or "black" in word.fontname.lower() for word in line)
            line_height = max(box.height, size, 1.0)
            is_heading = size >= max(body_size * 1.25, 12.5) or (
                bold and size >= body_size * 1.08 and len(text) < 120
            )
            is_title = is_heading and size >= max_size - 0.5 and box.y0 < page.height * 0.45
            is_header = box.y1 < page.height * 0.065 and not is_heading and len(text) < 120
            is_footer = box.y0 > page.height * 0.935 and not is_heading and len(text) < 120
            is_list = bool(line) and is_list_marker(line[0])

            if is_header:
                flush()
                append_line(SegmentType.page_header, line)
                continue
            if is_footer:
                flush()
                append_line(SegmentType.page_footer, line)
                continue
            if is_list:
                flush()
                append_line(SegmentType.list_item, line)
                continue
            if is_heading:
                kind = SegmentType.title if is_title else SegmentType.section_header
                if pending_kind is kind and pending_box is not None:
                    gap = box.y0 - pending_box.y1
                    if gap <= 0.8 * line_height and abs(pending_box.height - box.height) < line_height:
                        pending_words.extend(line)
                        pending_box = union(pending_box, box)
                        continue
                flush()
                pending_kind = kind
                pending_words = list(line)
                pending_box = box
                continue

            # Normal body text: merge wrapped lines into one paragraph block.
            if pending_kind is SegmentType.text and pending_box is not None:
                gap = box.y0 - pending_box.y1
                prev_height = max(pending_box.height / max(1, len(group_words_into_lines(pending_words))), 1.0)
                if gap <= 0.85 * max(prev_height, line_height):
                    pending_words.extend(line)
                    pending_box = union(pending_box, box)
                    continue
            flush()
            pending_kind = SegmentType.text
            pending_words = list(line)
            pending_box = box
        flush()
        return boxes


# ---------------------------------------------------------------------------
# Backend registry (lazy, load-once per process)

_BACKENDS: dict[tuple[object, ...], LayoutBackend] = {}
_BACKEND_LOCK = threading.Lock()


def get_backend(name: str, settings: Settings) -> LayoutBackend:
    if name == "heuristic":
        return HeuristicBackend()
    if name != "pp-doclayout-v4":
        raise ValueError(f"Unknown layout backend {name!r}")
    key = (
        name,
        str(settings.layout_model_path),
        settings.layout_model_repo,
        settings.layout_model_file,
        settings.device,
        settings.onnx_threads,
        settings.layout_confidence,
    )
    with _BACKEND_LOCK:
        backend = _BACKENDS.get(key)
        if backend is None:
            backend = PPDocLayoutV4Backend(settings)
            _BACKENDS[key] = backend
        return backend


def clear_backend_cache() -> None:
    """Drop cached backends (primarily for tests)."""
    with _BACKEND_LOCK:
        _BACKENDS.clear()
