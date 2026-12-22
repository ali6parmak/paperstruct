"""Run Docling's default Heron layout model on the comparison manifest.

Run in a separate environment that has ``docling`` installed (see
``benchmarks/layout_compare/README.md``):
    uv run --python /path/to/models-env/bin/python -m benchmarks.layout_compare.run_docling ...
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
HERON_REPO = "docling-project/docling-layout-heron"
HERON_REVISION = "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--confidence", type=float, default=0.05)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    import torch
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.object_detection_engine_options import TransformersObjectDetectionEngineOptions
    from docling.datamodel.stage_model_specs import OBJECT_DETECTION_LAYOUT_HERON
    from docling.models.inference_engines.object_detection import (
        ObjectDetectionEngineInput,
        create_object_detection_engine,
    )
    from huggingface_hub import hf_hub_download

    manifest = load_manifest(args.manifest)
    items = load_images(manifest, args.images_dir)
    if args.limit:
        items = items[: args.limit]

    options = TransformersObjectDetectionEngineOptions(score_threshold=args.confidence, compile_model=False)
    model_spec = OBJECT_DETECTION_LAYOUT_HERON.model_spec.model_copy(update={"revision": HERON_REVISION})
    engine = create_object_detection_engine(
        options=options,
        model_spec=model_spec,
        accelerator_options=AcceleratorOptions(device=args.device, num_threads=8),
        enable_remote_services=False,
    )
    engine.initialize()
    label_map = engine.get_label_mapping()
    weight_path = Path(hf_hub_download(HERON_REPO, "model.safetensors", revision=HERON_REVISION))
    model_bytes = weight_path.stat().st_size
    cuda = torch.cuda.is_available() and str(engine._device).startswith("cuda")

    def run(item: dict[str, Any]) -> tuple[list[dict[str, Any]], float]:
        if cuda:
            torch.cuda.synchronize()
        started = time.perf_counter()
        output = engine.predict(ObjectDetectionEngineInput(image=item["image"], metadata={"page_no": item["page"]["id"]}))
        if cuda:
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        predictions = []
        for label_id, score, bbox in zip(output.label_ids, output.scores, output.bboxes, strict=True):
            raw_label = label_map[int(label_id)]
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

    device = f"torch {torch.__version__} {engine._device}"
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
        "model_revision": HERON_REVISION,
        "confidence_threshold": args.confidence,
        "warmup_pages": min(args.warmup, len(items)),
        "input_size": 640,
        "torch_version": torch.__version__,
        "torch_peak_allocated_mb": peak_allocated,
        "torch_peak_reserved_mb": peak_reserved,
    }
    if monitor is not None:
        extra["gpu_peak_mb"] = round(monitor.peak_mb, 1)
    result = write_predictions(
        args.out,
        manifest=manifest,
        model="Docling Layout Heron",
        family="docling",
        backend="Transformers RT-DETRv2 (PyTorch)",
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
