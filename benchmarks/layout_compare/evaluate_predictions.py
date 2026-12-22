"""Evaluate standardized layout predictions against the pinned manifest.

Example:
    uv run python -m benchmarks.layout_compare.evaluate_predictions \
        --predictions benchmarks/layout_compare/results/*.json \
        --out benchmarks/layout_compare/results/summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from benchmarks.layout_compare.common import CLASSES, evaluate_ap50, load_manifest

DEFAULT_MANIFEST = Path("benchmarks/layout_compare/omnidocbench-subset.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--predictions", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    summaries: list[dict[str, Any]] = []
    for path in args.predictions:
        if path.name == "summary.json":
            continue
        pred = json.loads(path.read_text(encoding="utf-8"))
        metrics = evaluate_ap50(manifest, pred)
        summary = {
            "model": pred.get("model"),
            "family": pred.get("family"),
            "backend": pred.get("backend"),
            "device": pred.get("device"),
            "model_bytes": pred.get("model_bytes"),
            "model_revision": pred.get("model_revision"),
            "model_sha256": pred.get("model_sha256"),
            "confidence_threshold": pred.get("confidence_threshold"),
            "warmup_pages": pred.get("warmup_pages"),
            "input_size": pred.get("input_size"),
            "latency": pred.get("latency"),
            "peak_rss_mb": pred.get("peak_rss_mb"),
            "gpu_peak_mb": pred.get("gpu_peak_mb"),
            "torch_version": pred.get("torch_version"),
            "torch_peak_allocated_mb": pred.get("torch_peak_allocated_mb"),
            "torch_peak_reserved_mb": pred.get("torch_peak_reserved_mb"),
            "mAP50": metrics["mAP50"],
            "mAP50_predicted_classes": metrics["mAP50_predicted_classes"],
            "predicted_classes": metrics["predicted_classes"],
            "classes_evaluated": metrics["classes_evaluated"],
            "per_class": metrics["per_class"],
            "source_file": str(path),
        }
        summaries.append(summary)

    summaries.sort(key=lambda row: (-(row["mAP50"] or 0.0), str(row["model"])))
    print(
        f"{'model':34} {'device':34} {'mAP50':>6} {'med ms':>8} {'mean ms':>8} "
        f"{'RSS MB':>8} {'GPU MB':>8}"
    )
    for row in summaries:
        latency = row.get("latency") or {}
        print(
            f"{str(row['model'])[:34]:34} {str(row['device'])[:34]:34} "
            f"{row['mAP50']:>6.3f} {latency.get('median_ms_per_page', 0):>8.1f} "
            f"{latency.get('mean_ms_per_page', 0):>8.1f} {row.get('peak_rss_mb') or 0:>8.0f} "
            f"{row.get('gpu_peak_mb') or 0:>8.0f}"
        )
        print(
            "  "
            + " ".join(
                f"{label}={row['per_class'][label]['ap50']}"
                for label in CLASSES
                if row["per_class"][label]["ap50"] is not None
            )
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps({"manifest": manifest.get("dataset", {}), "models": summaries}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
