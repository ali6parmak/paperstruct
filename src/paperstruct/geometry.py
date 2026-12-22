"""Pure geometry and reading-order helpers.

Boxes are ``BBox`` objects or plain ``(x0, y0, x1, y1)`` tuples in a top-left
coordinate system. Functions never mutate their inputs.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import TypeVar

from paperstruct.schema import BBox

T = TypeVar("T")


def bbox(x0: float, y0: float, x1: float, y1: float) -> BBox:
    return BBox(x0=min(x0, x1), y0=min(y0, y1), x1=max(x0, x1), y1=max(y0, y1))


def clamp_bbox(box: BBox, width: float, height: float) -> BBox:
    return BBox(
        x0=min(max(box.x0, 0.0), width),
        y0=min(max(box.y0, 0.0), height),
        x1=min(max(box.x1, 0.0), width),
        y1=min(max(box.y1, 0.0), height),
    )


def intersection(box_a: BBox, box_b: BBox) -> BBox | None:
    x0 = max(box_a.x0, box_b.x0)
    y0 = max(box_a.y0, box_b.y0)
    x1 = min(box_a.x1, box_b.x1)
    y1 = min(box_a.y1, box_b.y1)
    if x1 <= x0 or y1 <= y0:
        return None
    return BBox(x0=x0, y0=y0, x1=x1, y1=y1)


def intersection_area(box_a: BBox, box_b: BBox) -> float:
    inter = intersection(box_a, box_b)
    return inter.area if inter else 0.0


def union(box_a: BBox, box_b: BBox) -> BBox:
    return BBox(
        x0=min(box_a.x0, box_b.x0),
        y0=min(box_a.y0, box_b.y0),
        x1=max(box_a.x1, box_b.x1),
        y1=max(box_a.y1, box_b.y1),
    )


def iou(box_a: BBox, box_b: BBox) -> float:
    inter = intersection_area(box_a, box_b)
    if inter <= 0:
        return 0.0
    denom = box_a.area + box_b.area - inter
    return inter / denom if denom > 0 else 0.0


def overlap_fraction(box_a: BBox, container: BBox) -> float:
    """Fraction of ``box_a``'s area covered by ``container``."""
    if box_a.area <= 0:
        return 0.0
    return intersection_area(box_a, container) / box_a.area


def contains_point(box: BBox, x: float, y: float, *, tolerance: float = 0.0) -> bool:
    return (
        box.x0 - tolerance <= x <= box.x1 + tolerance
        and box.y0 - tolerance <= y <= box.y1 + tolerance
    )


def center_inside(inner: BBox, outer: BBox, *, tolerance: float = 0.5) -> bool:
    cx, cy = inner.center
    return contains_point(outer, cx, cy, tolerance=tolerance)


def _projection_gaps(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Gaps between merged 1-D intervals, returned as (gap_start, gap_end)."""
    if not intervals:
        return []
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        elif end > merged[-1][1]:
            merged[-1][1] = end
    return [(merged[i][1], merged[i + 1][0]) for i in range(len(merged) - 1)]


def _axis_partition(
    boxes: Sequence[BBox],
    indices: Sequence[int],
    *,
    axis: str,
    min_gap: float,
) -> tuple[float, list[int], list[int]] | None:
    """Find the largest projection gap along one axis and split on it."""
    intervals: list[tuple[float, float]] = []
    for index in indices:
        box = boxes[index]
        intervals.append((box.x0, box.x1) if axis == "x" else (box.y0, box.y1))
    gaps = _projection_gaps(intervals)
    candidates = [(end - start, start, end) for start, end in gaps if end - start >= min_gap]
    if not candidates:
        return None
    size, gap_start, gap_end = max(candidates, key=lambda item: (item[0], -item[1]))
    split = (gap_start + gap_end) / 2.0
    before: list[int] = []
    after: list[int] = []
    for index in indices:
        box = boxes[index]
        center = (box.x0 + box.x1) / 2 if axis == "x" else (box.y0 + box.y1) / 2
        (before if center < split else after).append(index)
    if not before or not after:
        return None
    return size, before, after


def reading_order_cuts(
    boxes: Sequence[BBox],
    *,
    min_gap: float = 2.0,
    max_depth: int = 64,
) -> list[int]:
    """Return indices of ``boxes`` in reading order using recursive XY-cuts.

    At each step the widest projection gap across both axes is used as the cut.
    This naturally separates full-width headers, multi-column bodies and
    side-by-side elements. Ties degrade to top-to-bottom, left-to-right order.
    """
    indices = list(range(len(boxes)))
    ordered: list[int] = []

    def recurse(group: list[int], depth: int) -> None:
        if len(group) <= 1 or depth >= max_depth:
            ordered.extend(
                sorted(group, key=lambda i: (round(boxes[i].y0, 1), boxes[i].x0, boxes[i].y1, boxes[i].x1, i))
            )
            return
        x_cut = _axis_partition(boxes, group, axis="x", min_gap=min_gap)
        y_cut = _axis_partition(boxes, group, axis="y", min_gap=min_gap)
        # Prefer the wider gap. On a tie prefer a horizontal cut, which reads
        # top-to-bottom before splitting into columns.
        if y_cut is not None and (x_cut is None or y_cut[0] >= x_cut[0]):
            _, before, after = y_cut
        elif x_cut is not None:
            _, before, after = x_cut
        else:
            ordered.extend(
                sorted(group, key=lambda i: (round(boxes[i].y0, 1), boxes[i].x0, boxes[i].y1, boxes[i].x1, i))
            )
            return
        recurse(before, depth + 1)
        recurse(after, depth + 1)

    recurse(indices, 0)
    return ordered


def sort_indices_reading_order(
    boxes: Sequence[BBox],
    *,
    geometry_tolerance: float = 2.0,
) -> list[int]:
    return reading_order_cuts(boxes, min_gap=geometry_tolerance)


def reading_order_indices(items: Sequence[T], get_box: Callable[[T], BBox]) -> list[int]:
    """Convenience wrapper for arbitrary items with a box accessor."""
    return reading_order_cuts([get_box(item) for item in items])


def boxes_overlap_significantly(box_a: BBox, box_b: BBox, *, threshold: float = 0.5) -> bool:
    return overlap_fraction(box_a, box_b) >= threshold or overlap_fraction(box_b, box_a) >= threshold


def iter_intersecting(boxes: Iterable[BBox], probe: BBox) -> Iterable[int]:
    for index, box in enumerate(boxes):
        if intersection(box, probe) is not None:
            yield index
