"""Reproducible detector evaluation on the fixed COCO val2017 subset (batch B7).

Runs in the ML environment only (``UV_PROJECT_ENVIRONMENT=var/ml-venv``)::

    var/ml-venv/bin/python scripts/evaluate_detector.py --model detect-rfdetr-nano-coco --device mps

Protocol (docs/ml-strategy.md):

- The subset and the weights are verified against their recorded SHA-256 first.
- Images are processed one at a time (batch size 1), in manifest order, after ``--warmup``
  untimed predictions; decoding is timed separately from the model's own stages.
- mAP follows the COCO protocol (pycocotools ``COCOeval``, bbox) on predictions kept at
  confidence >= ``--map-threshold`` (default 0.001). Precision, recall and F1 are reported at the
  stated operating threshold (default 0.25) with IoU 0.5, per the strategy document.
- Memory: peak resident set size of the process, and Metal's driver allocation on MPS.
- Failures are counted per reason; an image that fails is excluded from the metrics, and the
  count is reported.

The result is one JSON file in ``backend/evaluation/results/``. A 500-image subset does not
establish production accuracy; these are internal technical measurements.
"""

import argparse
import contextlib
import hashlib
import io
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND / "src"))

from PIL import Image  # noqa: E402 - after the sys.path setup

from visioniq.ml.registry import REGISTRY  # noqa: E402 - after the sys.path setup
from visioniq.ml.types import DetectionOutput, InferenceParams  # noqa: E402 - after the sys.path setup
from visioniq.ml.weights import verified_weights  # noqa: E402 - after the sys.path setup

SUBSET = "coco-val2017-subset-v1"
DATA = BACKEND / "var" / "datasets" / "coco"
PACKAGES = (
    "torch",
    "torchvision",
    "rfdetr",
    "supervision",
    "transformers",
    "numpy",
    "pillow",
    "pycocotools",
)


def sysctl(name: str) -> str:
    try:
        return subprocess.run(  # noqa: S603 - fixed command, fixed sysctl names
            ["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def environment() -> dict[str, Any]:
    import torch

    return {
        "python": platform.python_version(),
        "packages": {name: metadata.version(name) for name in PACKAGES},
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": sysctl("machdep.cpu.brand_string"),
        "cpu_cores": os.cpu_count(),
        "memory_bytes": int(sysctl("hw.memsize") or 0),
        "torch_threads": torch.get_num_threads(),
        "mps_available": bool(torch.backends.mps.is_available()),
    }


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    return {
        "mean": statistics.fmean(values),
        "p50": percentile(values, 0.50),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "max": max(values),
        "min": min(values),
    }


def power_events(started: datetime, ended: datetime) -> list[str]:
    """macOS sleep and wake events between ``started`` and ``ended`` (from ``pmset -g log``). A
    run that overlaps one may have been throttled: its latency figures are flagged, not trusted."""
    try:
        log = subprocess.run(
            ["/usr/bin/pmset", "-g", "log"], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return ["pmset unavailable"]
    events = []
    for line in log.splitlines():
        try:
            stamp = datetime.strptime(line[:25], "%Y-%m-%d %H:%M:%S %z")
        except ValueError:
            continue
        kind = line[26:46].strip()
        if started <= stamp <= ended and kind in ("Sleep", "Wake", "DarkWake"):
            events.append(f"{stamp.isoformat()} {kind}")
    return events


def rss_bytes() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS


def iou(a: list[float], b: list[float]) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    w, h = max(0.0, min(ax2, bx2) - max(a[0], b[0])), max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = w * h
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def operating_point(
    predictions: list[dict[str, Any]],
    ground_truth: dict[str, Any],
    threshold: float,
    image_ids: list[int],
) -> dict[str, float]:
    """Precision, recall and F1 at ``threshold`` with IoU 0.5: greedy matching per image and
    class, highest score first; crowd regions are ignored. Only ``image_ids`` (the images
    actually evaluated) count: ground truth of skipped or failed images is not a miss."""
    evaluated = set(image_ids)
    truth: dict[tuple[int, int], list[list[float]]] = {}
    for annotation in ground_truth["annotations"]:
        if annotation["image_id"] in evaluated and not annotation.get("iscrowd"):
            truth.setdefault((annotation["image_id"], annotation["category_id"]), []).append(
                annotation["bbox"]
            )
    kept = sorted((p for p in predictions if p["score"] >= threshold), key=lambda p: -p["score"])
    used: set[tuple[tuple[int, int], int]] = set()
    true_positive = 0
    for prediction in kept:
        group = (prediction["image_id"], prediction["category_id"])
        best, best_iou = None, 0.5
        for index, box in enumerate(truth.get(group, [])):
            if (group, index) not in used and (overlap := iou(prediction["bbox"], box)) >= best_iou:
                best, best_iou = index, overlap
        if best is not None:
            used.add((group, best))
            true_positive += 1
    positives = sum(len(boxes) for boxes in truth.values())
    precision = true_positive / len(kept) if kept else 0.0
    recall = true_positive / positives if positives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": threshold, "iou": 0.5, "precision": precision, "recall": recall, "f1": f1}


def coco_map(
    predictions: list[dict[str, Any]], annotations_path: Path, image_ids: list[int]
) -> dict[str, float]:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO(str(annotations_path))
        detections = truth.loadRes(predictions) if predictions else None
        if detections is None:
            return {}
        evaluator = COCOeval(truth, detections, "bbox")
        evaluator.params.imgIds = image_ids
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    names = (
        "map_50_95",
        "map_50",
        "map_75",
        "map_small",
        "map_medium",
        "map_large",
        "ar_1",
        "ar_10",
        "ar_100",
        "ar_small",
        "ar_medium",
        "ar_large",
    )
    return dict(zip(names, (float(value) for value in evaluator.stats), strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--model", required=True, choices=sorted(REGISTRY))
    parser.add_argument("--device", required=True, choices=["cpu", "mps"])
    parser.add_argument("--cache-dir", type=Path, default=BACKEND / "var" / "models")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None, help="first N images (smoke runs only)")
    parser.add_argument("--map-threshold", type=float, default=0.001)
    parser.add_argument("--operating-threshold", type=float, default=0.25)
    parser.add_argument("--runtime", choices=["eager", "optimized"], default="eager")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    import torch

    from visioniq.ml.rfdetr_adapter import RFDETRDetector

    torch.manual_seed(args.seed)
    spec = REGISTRY[args.model]
    if spec.weights is None:
        sys.exit(f"refusing: {spec.key} has no pinned weights")
    manifest_path = BACKEND / "evaluation" / f"{SUBSET}.json"
    manifest = json.loads(manifest_path.read_text())
    images = manifest["images"][: args.limit] if args.limit else manifest["images"]
    image_dir = DATA / SUBSET
    for entry in images:
        if (
            hashlib.sha256((image_dir / entry["file_name"]).read_bytes()).hexdigest()
            != entry["sha256"]
        ):
            sys.exit(f"refusing: {entry['file_name']} does not match the manifest")
    weights = verified_weights(spec, args.cache_dir)

    started = datetime.now(UTC)
    rss_before = rss_bytes()
    detector = RFDETRDetector(spec, weights_path=weights, runtime=args.runtime)
    load_started = time.perf_counter()
    detector.load(args.device)
    load_ms = (time.perf_counter() - load_started) * 1000
    rss_after_load = rss_bytes()

    params = InferenceParams(confidence=args.map_threshold)
    first = Image.open(image_dir / images[0]["file_name"]).convert("RGB")
    for _ in range(args.warmup):
        detector.predict([first], params)

    cpu_started, wall_started = os.times(), time.perf_counter()
    records: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    failures: dict[str, int] = {}
    mps_peak = 0
    for entry in images:
        decode_started = time.perf_counter()
        try:
            with Image.open(image_dir / entry["file_name"]) as raw:
                image = raw.convert("RGB")
            decode_ms = (time.perf_counter() - decode_started) * 1000
            [result] = detector.predict([image], params)
        except Exception as exc:  # measured, not hidden: every failure is counted by type
            failures[type(exc).__name__] = failures.get(type(exc).__name__, 0) + 1
            continue
        records.append(record(entry["id"], decode_ms, result))
        predictions.extend(
            {
                "image_id": entry["id"],
                "category_id": d.class_id,
                "bbox": [d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1],
                "score": d.score,
            }
            for d in result.detections
        )
        if args.device == "mps":
            mps_peak = max(mps_peak, int(torch.mps.driver_allocated_memory()))
    wall_s = time.perf_counter() - wall_started
    cpu = os.times()
    cpu_s = (cpu.user - cpu_started.user) + (cpu.system - cpu_started.system)

    annotations_path = DATA / f"{SUBSET}.instances.json"
    ground_truth = json.loads(annotations_path.read_text())
    evaluated = [r["image_id"] for r in records]
    report: dict[str, Any] = {
        "run": {
            "started_utc": started.isoformat(),
            "model": spec.key,
            "variant": spec.variant,
            "weights_sha256": spec.weights.sha256,
            "device": args.device,
            "runtime": args.runtime,
            "stage_breakdown": detector.stage_breakdown,
            "input_resolution": spec.input_size,
            "batch_size": 1,
            "warmup": args.warmup,
            "seed": args.seed,
            "map_threshold": args.map_threshold,
            "subset": SUBSET,
            "subset_images_sha256": manifest["images_sha256"],
            "images_requested": len(images),
            "images_evaluated": len(records),
        },
        "environment": environment(),
        "load_ms": load_ms,
        "latency_ms": {
            stage: summary([r[stage] for r in records])
            for stage in (
                "decode_ms",
                "preprocess_ms",
                "inference_ms",
                "postprocess_ms",
                "model_total_ms",
            )
        },
        "throughput_images_per_s": len(records) / wall_s if wall_s else 0.0,
        "cpu_cores_busy_mean": cpu_s / wall_s if wall_s else 0.0,
        "memory_bytes": {
            "peak_rss_before_load": rss_before,
            "peak_rss_after_load": rss_after_load,
            "peak_rss_end": rss_bytes(),
            "mps_driver_peak": mps_peak if args.device == "mps" else None,
        },
        "failures": failures,
        "failure_rate": sum(failures.values()) / len(images) if images else 0.0,
        "detections_at_map_threshold": len(predictions),
        "dropped_at_map_threshold": {
            "degenerate_boxes": sum(r["dropped_degenerate"] for r in records),
            "unnamed_class_ids": sum(r["dropped_unnamed_class"] for r in records),
        },
        "coco_bbox": coco_map(predictions, annotations_path, evaluated),
        "operating_point": operating_point(
            predictions, ground_truth, args.operating_threshold, evaluated
        ),
    }
    events = power_events(started, datetime.now(UTC))
    report["power_events_during_run"] = events
    report["latency_trustworthy"] = not events
    detector.unload()
    out = (
        args.out
        or BACKEND / "evaluation" / "results" / f"{spec.key}-{args.device}-{args.runtime}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(
        json.dumps(
            {k: report[k] for k in ("load_ms", "throughput_images_per_s", "failures", "coco_bbox")},
            indent=1,
        )
    )


def record(image_id: int, decode_ms: float, result: DetectionOutput) -> dict[str, Any]:
    timings = result.timings
    return {
        "image_id": image_id,
        "decode_ms": decode_ms,
        "preprocess_ms": timings.preprocess_ms,
        "inference_ms": timings.inference_ms,
        "postprocess_ms": timings.postprocess_ms,
        "model_total_ms": timings.total_ms,
        "detections": len(result.detections),
        "dropped_degenerate": result.dropped_degenerate,
        "dropped_unnamed_class": result.dropped_unnamed_class,
    }


if __name__ == "__main__":
    main()
