"""Unit tests for the shared multi-model layout benchmark helpers."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.layout_compare.common import (
    CLASSES,
    canonical_label,
    evaluate_ap50,
    iou,
    latency_summary,
    polygon_to_bbox,
)

ROOT = Path(__file__).resolve().parents[1]


def _manifest(*boxes: tuple[str, list[float]]) -> dict:
    return {
        "pages": [
            {
                "id": "p1",
                "ground_truth": [{"label": label, "bbox": bbox} for label, bbox in boxes],
            }
        ]
    }


def _preds(*items: tuple[str, float, list[float]]) -> dict:
    return {
        "pages": [
            {
                "id": "p1",
                "predictions": [
                    {"label": label, "score": score, "bbox": bbox} for label, score, bbox in items
                ],
            }
        ]
    }


def test_iou_and_polygon_conversion() -> None:
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [10, 10, 20, 20]) == 0.0
    assert iou([0, 0, 10, 10], [0, 0, 10, 5]) == 0.5
    assert polygon_to_bbox([1, 5, 9, 2, 4, 8]) == [1.0, 2.0, 9.0, 8.0]


def test_canonical_label_maps_model_taxonomies() -> None:
    assert canonical_label("section_header") == "title"
    assert canonical_label("plain text") == "text"
    assert canonical_label("isolate_formula") == "formula"
    assert canonical_label("checkbox_selected") is None
    assert canonical_label("abandon") is None
    assert canonical_label(None) is None


def test_perfect_predictions_score_one() -> None:
    result = evaluate_ap50(
        _manifest(("text", [0, 0, 10, 10]), ("table", [20, 20, 40, 40])),
        _preds(("text", 0.9, [0, 0, 10, 10]), ("table", 0.8, [20, 20, 40, 40])),
    )
    assert result["mAP50"] == 1.0
    assert result["classes_evaluated"] == 2
    assert result["per_class"]["text"]["ap50"] == 1.0
    assert result["per_class"]["formula"]["ap50"] is None


def test_wrong_label_and_missed_box_are_not_matched() -> None:
    result = evaluate_ap50(
        _manifest(("text", [0, 0, 10, 10])),
        _preds(("title", 0.9, [0, 0, 10, 10]), ("text", 0.8, [0, 0, 2, 2])),
    )
    assert result["per_class"]["text"]["ap50"] == 0.0
    assert result["mAP50"] == 0.0


def test_false_positive_ranked_first_halves_ap() -> None:
    result = evaluate_ap50(
        _manifest(("text", [0, 0, 10, 10])),
        _preds(("text", 0.9, [50, 50, 60, 60]), ("text", 0.8, [0, 0, 10, 10])),
    )
    assert result["per_class"]["text"]["ap50"] == 0.5


def test_manifest_has_balanced_pinned_subset() -> None:
    manifest = json.loads((ROOT / "benchmarks/layout_compare/omnidocbench-subset.json").read_text())
    pages = manifest["pages"]
    assert len(pages) == 50
    assert len({page["id"] for page in pages}) == 50
    assert manifest["dataset"]["revision"] == "aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec"
    labels = {box["label"] for page in pages for box in page["ground_truth"]}
    assert labels == set(CLASSES)
    assert "list_item" not in labels
    assert sum(len(page["ground_truth"]) for page in pages) == 1672
    assert all(len(page["image_sha256"] or "") == 64 for page in pages)


def test_latency_summary() -> None:
    summary = latency_summary([10.0, 20.0, 30.0, 40.0])
    assert summary["median_ms_per_page"] == 25.0
    assert summary["mean_ms_per_page"] == 25.0
    assert summary["p95_ms_per_page"] == 40.0
    assert summary["pages"] == 4
