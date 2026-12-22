"""Run DocLayout-YOLO (DocStructBench checkpoint) on the comparison manifest.

Run in an environment that has ``doclayout-yolo`` and ``huggingface_hub``:
    /path/to/models-env/bin/python -m benchmarks.layout_compare.run_doclayout_yolo ...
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

DEFAULT_MANIFEST = Path("benchmarks/layout_compare/omnidocbench-subset.json")
DEFAULT_IMAGES = Path.home() / ".cache/paperstruct/benchmarks/omnidocbench/images"
MODEL_REPO = "juliozhao/DocLayout-YOLO-DocStructBench"
MODEL_FILE = "doclayout_yolo_docstructbench_imgsz1024.pt"
MODEL_REVISION = "8c3299a30b8ff29a1503c4431b035b93220f7b11"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--confidence", type=float, default=0.05)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    import torch
    from doclayout_yolo import YOLOv10
    from huggingface_hub import hf_hub_download

    manifest = load_manifest(args.manifest)
    items = load_images(manifest, args.images_dir)
    if args.limit:
        items = items[: args.limit]

    weight_path = Path(hf_hub_download(MODEL_REPO, MODEL_FILE, revision=MODEL_REVISION))
    model_bytes = weight_path.stat().st_size
    model = YOLOv10(str(weight_path))
    names = {int(k): str(v) for k, v in model.names.items()}
    cuda = torch.cuda.is_available() and str(args.device).startswith("cuda")

    def run(item: dict[str, Any]) -> tuple[list[dict[str, Any]], float]:
        if cuda:
            torch.cuda.synchronize()
        started = time.perf_counter()
        results = model.predict(
            item["image"],
            imgsz=args.imgsz,
            conf=args.confidence,
            device=args.device,
            verbose=False,
        )
        if cuda:
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        predictions = []
        result = results[0]
        for bbox, score, cls in zip(
            result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist(), strict=True
        ):
            raw_label = names.get(int(cls), str(int(cls)))
            label = canonical_label(raw_label)
            if label is None:
                continue
            predictions.append(
                {
                    "label": label,
                    "raw_label": raw_label,
                    "score": round(float(score), 6),
                    "bbox": [round(float(v), 2) for v in bbox],
                }
            )
        return predictions, elapsed_ms

    for item in items[: args.warmup]:
        run(item)

    device = f"torch {torch.__version__} {args.device}"
    monitor = NvmlMonitor() if cuda else None
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    pages_out: list[dict[str, Any]] = []
    latencies: list[float] = []
    for item in items:
        predictions, elapsed_ms = run(item)
        latencies.append(elapsed_ms)
        pages_out.append({"id": item["page"]["id"], "latency_ms": round(elapsed_ms, 3), "predictions": predictions})
        if monitor is not None:
            monitor.sample()
    peak_allocated = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if cuda else None
    peak_reserved = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1) if cuda else None
    if monitor is not None:
        monitor.close()

    extra: dict[str, Any] = {
        "model_bytes": model_bytes,
        "model_revision": MODEL_REVISION,
        "confidence_threshold": args.confidence,
        "warmup_pages": min(args.warmup, len(items)),
        "input_size": args.imgsz,
        "torch_version": torch.__version__,
        "torch_peak_allocated_mb": peak_allocated,
        "torch_peak_reserved_mb": peak_reserved,
        "classes": list(names.values()),
    }
    if monitor is not None:
        extra["gpu_peak_mb"] = round(monitor.peak_mb, 1)
    result = write_predictions(
        args.out,
        manifest=manifest,
        model="DocLayout-YOLO DocStructBench",
        family="doclayout-yolo",
        backend="PyTorch YOLOv10",
        device=device,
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
