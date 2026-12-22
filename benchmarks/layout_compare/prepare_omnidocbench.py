"""Prepare the pinned 50-page OmniDocBench layout comparison subset.

The annotation file and images are downloaded from a pinned Hugging Face
dataset revision. Images are stored in a local cache directory (not committed);
the generated manifest records their URLs and SHA-256 hashes so results are
reproducible.

Example:
    uv run python benchmarks/layout_compare/prepare_omnidocbench.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

from benchmarks.layout_compare.common import CLASSES, OMNIDOC_LABEL_MAP, polygon_to_bbox

DATASET = "opendatalab/OmniDocBench"
DATASET_REVISION = "aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec"
ANNOTATION_FILE = "OmniDocBench.json"
DEFAULT_MANIFEST = Path("benchmarks/layout_compare/omnidocbench-subset.json")
DEFAULT_CACHE = Path.home() / ".cache/paperstruct/benchmarks/omnidocbench"

# Masks/abandoned regions are ignored for page scoring. list_group stays in the
# scoring signal (it is a useful layout cue) even though it is not part of the
# comparable evaluation taxonomy.
IGNORE_CATEGORIES = {c for c, mapped in OMNIDOC_LABEL_MAP.items() if mapped is None and c != "list_group"}
SCORING_WEIGHTS = {
    "table": 8,
    "figure": 4,
    "equation_isolated": 4,
    "list_group": 8,
    "page_footnote": 5,
    "figure_footnote": 4,
    "table_footnote": 4,
    "figure_caption": 2,
    "table_caption": 2,
    "code_txt": 4,
    "header": 1,
    "footer": 1,
    "title": 1,
}


def _download(url: str, dest: Path, *, retries: int = 3) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            req = Request(url, headers={"User-Agent": "paperstruct-layout-benchmark"})
            with urlopen(req, timeout=120) as response, tmp.open("wb") as handle:
                while chunk := response.read(1024 * 1024):
                    handle.write(chunk)
            tmp.replace(dest)
            return
        except Exception as exc:
            last_error = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Could not download {url}: {last_error}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _image_url(image_path: str) -> str:
    quoted = quote(image_path, safe="/")
    return f"https://huggingface.co/datasets/{DATASET}/resolve/{DATASET_REVISION}/images/{quoted}"


def _select_pages(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_items: list[dict[str, Any]] = []
    for idx, page in enumerate(pages):
        info = page["page_info"]
        attr = info["page_attribute"]
        cats = Counter(
            item["category_type"]
            for item in page.get("layout_dets", [])
            if item["category_type"] not in IGNORE_CATEGORIES
        )
        score = sum(SCORING_WEIGHTS.get(c, 0) * min(n, 3) for c, n in cats.items())
        score += min(len(cats), 8)
        if not cats:
            score -= 100
        rec = {
            "idx": idx,
            "source": attr["data_source"],
            "language": attr["language"],
            "score": score,
            "cats": cats,
            "page": page,
        }
        by_source[attr["data_source"]].append(rec)
        all_items.append(rec)

    selected: list[dict[str, Any]] = []
    used: set[int] = set()

    # 4 pages per document source, prioritising rare structural classes.
    for source in sorted(by_source):
        ranked = sorted(by_source[source], key=lambda item: (-item["score"], item["idx"]))
        for rec in ranked[:4]:
            selected.append(rec)
            used.add(rec["idx"])

    # Add equation-bearing pages with moderate formula density (1..8 boxes).
    equation_candidates: list[tuple[float, dict[str, Any]]] = []
    for source in sorted(by_source):
        candidates = []
        for rec in by_source[source]:
            if rec["idx"] in used:
                continue
            eq = rec["cats"]["equation_isolated"] + rec["cats"]["equation_semantic"]
            if 1 <= eq <= 8:
                bonus = rec["score"] + eq * 2 + rec["cats"]["table"] * 3 + rec["cats"]["figure"] * 2
                bonus += rec["cats"]["list_group"] * 3
                candidates.append((bonus, rec))
        if candidates:
            equation_candidates.append(sorted(candidates, key=lambda x: (-x[0], x[1]["idx"]))[0])
    equation_candidates.sort(key=lambda x: (-x[0], x[1]["idx"]))
    for _bonus, rec in equation_candidates[:5]:
        selected.append(rec)
        used.add(rec["idx"])

    # Fill remaining slots with high-signal English pages for language balance.
    english = [
        rec
        for rec in all_items
        if rec["language"] == "english" and rec["idx"] not in used
    ]
    english.sort(key=lambda item: (-item["score"], item["idx"]))
    for rec in english:
        if len(selected) >= 50:
            break
        selected.append(rec)
        used.add(rec["idx"])

    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--manifest-only", action="store_true", help="Do not download page images.")
    args = parser.parse_args()

    cache = args.cache_dir.expanduser()
    images_dir = cache / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    annotation_path = cache / ANNOTATION_FILE
    if not annotation_path.exists():
        annotation_url = f"https://huggingface.co/datasets/{DATASET}/resolve/{DATASET_REVISION}/{ANNOTATION_FILE}"
        print(f"Downloading {annotation_url}")
        _download(annotation_url, annotation_path)
    raw_pages: list[dict[str, Any]] = json.loads(annotation_path.read_text(encoding="utf-8"))
    selected = _select_pages(raw_pages)

    def build_entry(rec: dict[str, Any]) -> dict[str, Any]:
        page = rec["page"]
        info = page["page_info"]
        image_path = info["image_path"]
        suffix = Path(image_path).suffix.lower() or ".png"
        page_id = f"omni_{rec['idx']:04d}"
        image_file = f"{page_id}{suffix}"
        local_path = images_dir / image_file
        url = _image_url(image_path)
        if not args.manifest_only:
            if not local_path.exists():
                _download(url, local_path)
            sha = _sha256(local_path)
            size = local_path.stat().st_size
        else:
            sha = None
            size = None
        gt = []
        for item in page.get("layout_dets", []):
            label = OMNIDOC_LABEL_MAP.get(item["category_type"])
            if label is None or label not in CLASSES:
                continue
            gt.append(
                {
                    "label": label,
                    "raw_category": item["category_type"],
                    "bbox": [round(v, 2) for v in polygon_to_bbox(item["poly"])],
                    "order": item.get("order"),
                }
            )
        return {
            "id": page_id,
            "page_index": rec["idx"],
            "page_no": info.get("page_no"),
            "source": rec["source"],
            "language": rec["language"],
            "layout": info["page_attribute"].get("layout"),
            "width": info["width"],
            "height": info["height"],
            "image_path": image_path,
            "image_file": image_file,
            "image_url": url,
            "image_sha256": sha,
            "image_bytes": size,
            "ground_truth": gt,
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        entries = list(pool.map(build_entry, selected))

    manifest = {
        "dataset": {
            "name": DATASET,
            "revision": DATASET_REVISION,
            "annotation_file": ANNOTATION_FILE,
        },
        "selection": {
            "pages": len(entries),
            "gt_boxes": sum(len(entry["ground_truth"]) for entry in entries),
            "sources": dict(sorted(Counter(entry["source"] for entry in entries).items())),
            "languages": dict(sorted(Counter(entry["language"] for entry in entries).items())),
            "layouts": dict(sorted(Counter(entry["layout"] for entry in entries).items())),
            "policy": (
                "Stratified stress subset: 4 highest-signal pages per source, 5 additional "
                "equation-bearing pages, 5 additional high-signal English pages; evaluated "
                "in a merged 10-class DocLayNet-style taxonomy."
            ),
        },
        "taxonomy": {
            "classes": CLASSES,
            "mapping": OMNIDOC_LABEL_MAP,
        },
        "pages": entries,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.manifest}: {len(entries)} pages, {manifest['selection']['gt_boxes']} GT boxes")
    print("Sources:", manifest["selection"]["sources"])
    print("Languages:", manifest["selection"]["languages"])
    if not args.manifest_only:
        print(f"Images: {images_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
