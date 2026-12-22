from __future__ import annotations

import pytest

from paperstruct.geometry import (
    BBox,
    bbox,
    boxes_overlap_significantly,
    center_inside,
    clamp_bbox,
    contains_point,
    intersection,
    intersection_area,
    iou,
    overlap_fraction,
    reading_order_cuts,
    sort_indices_reading_order,
    union,
)


def test_intersection_and_iou() -> None:
    a = bbox(0, 0, 10, 10)
    b = bbox(5, 0, 15, 10)
    assert intersection(a, b) == bbox(5, 0, 10, 10)
    assert intersection_area(a, b) == 50
    assert iou(a, b) == pytest.approx(50 / 150)
    assert intersection(a, bbox(20, 20, 30, 30)) is None
    assert iou(a, bbox(20, 20, 30, 30)) == 0.0


def test_overlap_fraction_and_containment() -> None:
    outer = bbox(0, 0, 100, 100)
    inner = bbox(25, 25, 75, 75)
    assert overlap_fraction(inner, outer) == 1.0
    assert overlap_fraction(outer, inner) == 0.25
    assert contains_point(outer, 50, 50)
    assert not contains_point(outer, 101, 50)
    assert center_inside(inner, outer)
    assert boxes_overlap_significantly(inner, outer)


def test_geometry_helpers_do_not_mutate_and_support_union_clamp() -> None:
    a = bbox(0, 0, 10, 10)
    b = bbox(5, 5, 20, 20)
    assert union(a, b) == bbox(0, 0, 20, 20)
    clamped = clamp_bbox(bbox(-5, -2, 50, 80), 30, 40)
    assert clamped == BBox(x0=0, y0=0, x1=30, y1=40)
    assert a == bbox(0, 0, 10, 10)


def test_reading_order_single_column() -> None:
    boxes = [
        bbox(40, 300, 300, 350),
        bbox(40, 40, 300, 70),
        bbox(40, 100, 300, 180),
        bbox(40, 200, 300, 250),
    ]
    assert sort_indices_reading_order(boxes) == [1, 2, 3, 0]


def test_reading_order_two_columns_with_header_and_footer() -> None:
    header = bbox(40, 20, 560, 50)
    left_top = bbox(40, 100, 260, 160)
    left_bottom = bbox(40, 190, 260, 290)
    right_top = bbox(320, 100, 560, 180)
    right_bottom = bbox(320, 200, 560, 260)
    footer = bbox(40, 740, 560, 770)
    boxes = [right_bottom, left_bottom, footer, right_top, header, left_top]
    order = [boxes[i] for i in sort_indices_reading_order(boxes)]
    assert order == [header, left_top, left_bottom, right_top, right_bottom, footer]


def test_reading_order_side_by_side_elements() -> None:
    left = bbox(20, 100, 200, 160)
    right = bbox(240, 100, 420, 160)
    top = bbox(20, 20, 420, 60)
    boxes = [right, top, left]
    # Indices: 0=right, 1=top, 2=left -> top, left, right.
    assert sort_indices_reading_order(boxes) == [1, 2, 0]


def test_reading_order_deterministic_fallback_for_identical_boxes() -> None:
    boxes = [bbox(0, 0, 10, 10), bbox(0, 0, 10, 10)]
    assert reading_order_cuts(boxes) == [0, 1]
