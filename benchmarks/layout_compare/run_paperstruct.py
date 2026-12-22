"""Run Paperstruct PP-DocLayoutV4 on the layout comparison manifest.

Example:
    uv run python -m benchmarks.layout_compare.run_paperstruct \
        --device cpu --out benchmarks/layout_compare/results/paperstruct-cpu.json
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from benchmarks.layout_compare.common import (
    NvmlMonitor,
    canonical_label,
    load_images,
    load_manifest,
    write_predictions,
)

from paperstruct.config import Settings
from paperstruct.ingest import PageData
from paperstruct.layout import LayoutInput, PPDocLayoutV4Backend
from paperstruct.model_store import ensure_layout_model

DEFAULT_MANIFEST = Path("benchmarks/layout_compare/omnidocbench-subset.json")
DEFAULT_IMAGES = Path.home() / ".cache/paperstruct/benchmarks/omnidocbench/images"
DEFAULT_MODEL_REVISION = "c13cb9ad9cc1dcfc8f7752fe3f1ed4481b422a69"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    parser.add_argument("--confidence", type=float, default=0.05)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    settings = Settings(device=args.device, layout_confidence=args.confidence)
    model_path = ensure_layout_model(settings)
    model_bytes = model_path.stat().st_size
    backend = PPDocLayoutV4Backend(settings)
    items = load_images(manifest, args.images_dir)
    if args.limit:
        items = items[: args.limit]

    def run(item: dict[str, Any]) -> tuple[list[dict[str, Any]], float]:
        page = item["page"]
        image = item["image"]
        page_data = PageData(number=int(page.get("page_no") or 1), width=float(image.width), height=float(image.height))
        started = time.perf_counter()
        boxes = backend.detect_batch([LayoutInput(page=page_data, image=image)])[0]
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        predictions = []
        for box in boxes:
            label = canonical_label(box.type.value)
            if label is None:
                continue
            predictions.append(
                {
                    "label": label,
                    "raw_label": box.raw_label,
                    "score": round(float(box.confidence or 0.0), 6),
                    "bbox": [round(box.bbox.x0, 2), round(box.bbox.y0, 2), round(box.bbox.x1, 2), round(box.bbox.y1, 2)],
                }
            )
        return predictions, elapsed_ms

    for item in items[: args.warmup]:
        run(item)

    is_cuda = "CUDAExecutionProvider" in backend.device
    monitor = NvmlMonitor() if is_cuda else None
    pages_out: list[dict[str, Any]] = []
    latencies: list[float] = []
    for item in items:
        predictions, elapsed_ms = run(item)
        latencies.append(elapsed_ms)
        pages_out.append({"id": item["page"]["id"], "latency_ms": round(elapsed_ms, 3), "predictions": predictions})
        if monitor is not None:
            monitor.sample()
    if monitor is not None:
        monitor.close()

    extra = {
        "model_bytes": model_bytes,
        "model_revision": DEFAULT_MODEL_REVISION,
        "model_sha256": settings.layout_model_sha256,
        "confidence_threshold": args.confidence,
        "warmup_pages": min(args.warmup, len(items)),
        "input_size": 800,
    }
    if monitor is not None:
        extra["gpu_peak_mb"] = round(monitor.peak_mb, 1)
    result = write_predictions(
        args.out,
        manifest=manifest,
        model="PP-DocLayoutV4",
        family="paperstruct",
        backend="ONNX Runtime",
        device=backend.device,
        pages=pages_out,
        latencies_ms=latencies,
        extra=extra,
    )
    print(
        f"{result['model']} [{result['device']}]: {result['latency']['median_ms_per_page']:.1f} ms/page median, "
        f"{result['latency']['mean_ms_per_page']:.1f} ms/page mean, peak RSS {result['peak_rss_mb']:.0f} MB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
