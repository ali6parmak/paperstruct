"""Shared taxonomy, metrics and timing helpers for layout model comparisons.

The benchmark evaluates all models in one consolidated 10-class taxonomy derived
from DocLayNet (Title and Section-header are merged into ``title``). This keeps
cross-model label mapping unambiguous while preserving the classes that matter
for document structure.
"""

from __future__ import annotations

import json
import math
import os
import resource
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

# OmniDocBench's ``list_group`` annotates an entire list as one container box,
# whereas layout models emit individual list items. It is excluded from the
# cross-model taxonomy rather than scored with a misleading zero AP.
CLASSES = [
    "text",
    "title",
    "table",
    "picture",
    "formula",
    "caption",
    "footnote",
    "page_header",
    "page_footer",
]

# OmniDocBench annotations use fine-grained categories. Map them to the common
# taxonomy; mask/abandon categories are excluded from evaluation.
OMNIDOC_LABEL_MAP: dict[str, str | None] = {
    "text_block": "text",
    "code_txt": "text",
    "reference": "text",
    "equation_explanation": "text",
    "title": "title",
    "table": "table",
    "figure": "picture",
    "equation_isolated": "formula",
    "equation_semantic": "formula",
    "figure_caption": "caption",
    "table_caption": "caption",
    "equation_caption": "caption",
    "code_txt_caption": "caption",
    "list_group": None,
    "page_footnote": "footnote",
    "figure_footnote": "footnote",
    "table_footnote": "footnote",
    "header": "page_header",
    "footer": "page_footer",
    "page_number": "page_footer",
    # Masks / abandoned regions are not layout instances.
    "abandon": None,
    "text_mask": None,
    "chart_mask": None,
    "table_mask": None,
    "unknown_mask": None,
    "organic_chemical_formula_mask": None,
    "need_mask": None,
    "algorithm_mask": None,
}

# Output-label normalization used by model adapters. DocLayNet-style names and
# Paperstruct SegmentType values are merged into the common taxonomy.
MODEL_LABEL_ALIASES: dict[str, str | None] = {
    "text": "text",
    "text_block": "text",
    "plain_text": "text",
    "code": "text",
    "paragraph": "text",
    "paragraph_title": "title",
    "reference": "text",
    "reference_content": "text",
    "title": "title",
    "doc_title": "title",
    "section_header": "title",
    "section-header": "title",
    "sectionheader": "title",
    "heading": "title",
    "table": "table",
    "table_content": "table",
    "picture": "picture",
    "figure": "picture",
    "image": "picture",
    "chart": "picture",
    "formula": "formula",
    "display_formula": "formula",
    "inline_formula": "formula",
    "isolate_formula": "formula",
    "equation": "formula",
    "caption": "caption",
    "figure_title": "caption",
    "figure_caption": "caption",
    "table_caption": "caption",
    "formula_caption": "caption",
    "list_item": "list_item",
    "list-item": "list_item",
    "list": "list_item",
    "footnote": "footnote",
    "page_footnote": "footnote",
    "table_footnote": "footnote",
    "figure_footnote": "footnote",
    "vision_footnote": "footnote",
    "page_header": "page_header",
    "page-header": "page_header",
    "header": "page_header",
    "page_footer": "page_footer",
    "page-footer": "page_footer",
    "footer": "page_footer",
    "abandon": None,
}


def canonical_label(raw: str | None) -> str | None:
    if not raw:
        return None
    key = raw.strip().lower().replace(" ", "_")
    return MODEL_LABEL_ALIASES.get(key)


def polygon_to_bbox(poly: list[float] | list[list[float]]) -> list[float]:
    if not poly:
        return [0.0, 0.0, 0.0, 0.0]
    if isinstance(poly[0], (list, tuple)):
        xs = [float(p[0]) for p in poly]  # type: ignore[index]
        ys = [float(p[1]) for p in poly]  # type: ignore[index]
    else:
        flat = [float(v) for v in poly]  # type: ignore[arg-type]
        xs = flat[0::2]
        ys = flat[1::2]
    return [min(xs), min(ys), max(xs), max(ys)]


def iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _average_precision(precisions: list[float], recalls: list[float]) -> float:
    if not precisions:
        return 0.0
    mrec = [0.0, *recalls, 1.0]
    mpre = [0.0, *precisions, 0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap = 0.0
    for i in range(len(mrec) - 1):
        if mrec[i + 1] != mrec[i]:
            ap += (mrec[i + 1] - mrec[i]) * mpre[i + 1]
    return ap


def evaluate_ap50(
    manifest: dict[str, Any],
    predictions: dict[str, Any],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute per-class AP@0.5 in the shared 10-class taxonomy.

    ``predictions['pages']`` is a list of ``{id, predictions: [{label, score, bbox}]}``.
    Class-agnostic matching is per class and per page, with greedy highest-IoU
    matching of detections sorted by confidence.
    """
    pred_by_page = {str(p["id"]): p.get("predictions", []) for p in predictions.get("pages", [])}
    gt_by_page: dict[str, list[dict[str, Any]]] = {}
    gt_count: dict[str, int] = defaultdict(int)
    for page in manifest["pages"]:
        pid = str(page["id"])
        boxes = [g for g in page.get("ground_truth", []) if g.get("label") in CLASSES]
        gt_by_page[pid] = boxes
        for box in boxes:
            gt_count[box["label"]] += 1

    per_class: dict[str, dict[str, Any]] = {}
    for label in CLASSES:
        gt_total = gt_count.get(label, 0)
        if gt_total == 0:
            per_class[label] = {"gt": 0, "predictions": 0, "ap50": None}
            continue
        detections: list[tuple[float, str, list[float], str]] = []
        for page in manifest["pages"]:
            pid = str(page["id"])
            for pred in pred_by_page.get(pid, []):
                if pred.get("label") != label:
                    continue
                score = float(pred.get("score", 1.0))
                bbox = [float(v) for v in pred["bbox"]]
                detections.append((score, pid, bbox, str(pred.get("raw_label", label))))
        detections.sort(key=lambda item: (-item[0], item[1]))
        matched: dict[str, set[int]] = defaultdict(set)
        tp: list[int] = []
        fp: list[int] = []
        for _score, pid, bbox, _raw in detections:
            gt_boxes = [g for g in gt_by_page.get(pid, []) if g["label"] == label]
            best_iou = 0.0
            best_idx: int | None = None
            for idx, gt in enumerate(gt_boxes):
                if idx in matched[pid]:
                    continue
                overlap = iou(bbox, [float(v) for v in gt["bbox"]])
                if overlap > best_iou:
                    best_iou = overlap
                    best_idx = idx
            if best_idx is not None and best_iou >= iou_threshold:
                matched[pid].add(best_idx)
                tp.append(1)
                fp.append(0)
            else:
                tp.append(0)
                fp.append(1)
        if not detections:
            per_class[label] = {"gt": gt_total, "predictions": 0, "ap50": 0.0}
            continue
        cum_tp = 0
        cum_fp = 0
        precisions: list[float] = []
        recalls: list[float] = []
        for t, f in zip(tp, fp, strict=True):
            cum_tp += t
            cum_fp += f
            precisions.append(cum_tp / max(1, cum_tp + cum_fp))
            recalls.append(cum_tp / max(1, gt_total))
        per_class[label] = {
            "gt": gt_total,
            "predictions": len(detections),
            "ap50": round(_average_precision(precisions, recalls), 4),
        }

    available = [v["ap50"] for v in per_class.values() if v["ap50"] is not None]
    m_ap = sum(available) / len(available) if available else 0.0
    gt_present = [label for label in CLASSES if gt_count.get(label, 0) > 0]
    predicted_classes = [
        label
        for label in CLASSES
        if per_class[label]["predictions"] > 0 and per_class[label]["ap50"] is not None
    ]
    supported_ap = [per_class[label]["ap50"] for label in predicted_classes]
    return {
        "iou_threshold": iou_threshold,
        "taxonomy": CLASSES,
        "mAP50": round(m_ap, 4),
        "mAP50_predicted_classes": round(sum(supported_ap) / len(supported_ap), 4) if supported_ap else 0.0,
        "predicted_classes": predicted_classes,
        "classes_evaluated": len(gt_present),
        "per_class": per_class,
    }


def latency_summary(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0, "total": 0.0, "pages": 0}
    ordered = sorted(latencies_ms)
    p95_idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * 0.95) - 1))
    return {
        "mean_ms_per_page": round(statistics.mean(ordered), 3),
        "median_ms_per_page": round(statistics.median(ordered), 3),
        "p95_ms_per_page": round(ordered[p95_idx], 3),
        "total_ms": round(sum(ordered), 3),
        "pages": len(ordered),
    }


def peak_rss_mb() -> float:
    # Linux reports ru_maxrss in KiB.
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


class NvmlMonitor:
    """Best-effort per-process GPU memory sampler using NVML."""

    def __init__(self, device_index: int = 0) -> None:
        self.peak_mb = 0.0
        self._handle: Any = None
        self._nvml: Any = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        except Exception:
            self._handle = None

    def sample(self) -> None:
        if self._handle is None or self._nvml is None:
            return
        try:
            processes = self._nvml.nvmlDeviceGetComputeRunningProcesses(self._handle)
            for process in processes:
                if int(process.pid) == os.getpid() and process.usedGpuMemory is not None:
                    self.peak_mb = max(self.peak_mb, float(process.usedGpuMemory) / (1024.0 * 1024.0))
        except Exception:
            return

    def close(self) -> None:
        if self._nvml is None:
            return
        try:
            self._nvml.nvmlShutdown()
        except Exception:
            return
        self._nvml = None
        self._handle = None


def load_manifest(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_images(manifest: dict[str, Any], images_dir: str | Path) -> list[dict[str, Any]]:
    from PIL import Image

    base = Path(images_dir)
    pages: list[dict[str, Any]] = []
    for page in manifest["pages"]:
        path = base / page["image_file"]
        image = Image.open(path).convert("RGB")
        pages.append({"page": page, "image": image, "image_path": str(path)})
    return pages


def write_predictions(
    out_path: str | Path,
    *,
    manifest: dict[str, Any],
    model: str,
    family: str,
    backend: str,
    device: str,
    pages: list[dict[str, Any]],
    latencies_ms: list[float],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "model": model,
        "family": family,
        "backend": backend,
        "device": device,
        "manifest": manifest.get("dataset", {}),
        "selection": manifest.get("selection", {}),
        "pages": pages,
        "latency": latency_summary(latencies_ms),
        "peak_rss_mb": peak_rss_mb(),
    }
    if extra:
        result.update(extra)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def now_ms() -> float:
    return time.perf_counter() * 1000.0
