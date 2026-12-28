"""Native platform check of the ML runtime: real inference with the verified checkpoints.

Run on the machine (or in the container) being verified, never under emulation:

    VISIONIQ_MODEL_CACHE=/models python scripts/platform_check.py [photo ...]

Prints one JSON document: the machine and package versions, then for each model configuration
(Faster R-CNN at job and live resolution, ResNet-50) the load time, the median and p95 of five
inferences on each photo, the top results, and the process's peak RSS; and the same loads with
``VISIONIQ_MODEL_MMAP`` off, in a fresh process, for the memory comparison. Exits 1 if anything
fails (a missing or unverified checkpoint, a wrong architecture, no detection on any photo).
Used by .github/workflows/amd64-verify.yml; the numbers are measurements of that runner only.
"""

import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def default_samples() -> list[Path]:
    """The demo photos, when the script runs from the repository (not mounted alone in an image)."""
    return sorted((Path(__file__).resolve().parents[2] / "demo" / "samples").glob("*.jpg"))


def _rss_mib() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1048576 if sys.platform == "darwin" else 1024), 1)


def measure(photos: list[Path]) -> dict[str, Any]:
    import torch
    from PIL import Image

    from visioniq.ml import analysis
    from visioniq.ml.catalogue import CLS, DET, available

    for key in (DET, CLS):
        if not available(key):
            raise SystemExit(f"checkpoint {key} missing or failed SHA-256 verification")
    images = []
    for path in photos:
        with Image.open(path) as opened:
            images.append((path.name, opened.convert("RGB")))
    results: dict[str, Any] = {}
    for key, live in ((DET, False), (DET, True), (CLS, False)):
        started = time.perf_counter()
        analysis.load(key, live=live)
        load_ms = (time.perf_counter() - started) * 1000
        name = f"{key}{' (live)' if live else ''}"
        runs: dict[str, Any] = {}
        for photo, image in images:
            times = []
            result: dict[str, Any] = {}
            for _ in range(5):
                result, _, timing = analysis.infer(image, key, 0.5, live=live)
                times.append(timing["inference_ms"])
            if key == DET:
                top = [(d["label"], round(d["score"], 3)) for d in result["detections"][:5]]
            else:
                top = [(p["label"], round(p["score"], 3)) for p in result["predictions"][:3]]
            runs[photo] = {
                "median_ms": round(statistics.median(times), 1),
                "p95_ms": round(sorted(times)[-1], 1),
                "top": top,
            }
        results[name] = {"load_ms": round(load_ms, 1), "photos": runs}
    detected = any(
        run["top"]
        for name, entry in results.items()
        if name.startswith(DET)
        for run in entry["photos"].values()
    )
    return {
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "mmap": os.environ.get("VISIONIQ_MODEL_MMAP", "1"),
        "models": results,
        "peak_rss_mib": _rss_mib(),
        "detected": detected,
    }


def main(argv: list[str]) -> int:
    if argv and argv[0] == "--child":
        print(json.dumps(measure([Path(p) for p in argv[1:]])))
        return 0
    photos = [Path(p) for p in argv] or default_samples()
    if not photos:
        raise SystemExit("no photos: pass paths or keep demo/samples next to this script")
    import PIL
    import torchvision

    report: dict[str, Any] = {
        "machine": platform.machine(),
        "system": platform.platform(),
        "python": platform.python_version(),
        "pillow": PIL.__version__,
        "torchvision": torchvision.__version__,
        "photos": [p.name for p in photos],
    }
    runs = {}
    for flag in ("1", "0"):  # mapped (the cloud default), then private copies
        env = {**os.environ, "VISIONIQ_MODEL_MMAP": flag}
        child = subprocess.run(
            [sys.executable, __file__, "--child", *map(str, photos)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if child.returncode != 0:
            sys.stderr.write(child.stderr)
            return 1
        runs["mmap_on" if flag == "1" else "mmap_off"] = json.loads(child.stdout)
    report["runs"] = runs
    print(json.dumps(report, indent=2))
    on, off = runs["mmap_on"], runs["mmap_off"]
    same = all(
        on["models"][m]["photos"][p]["top"] == off["models"][m]["photos"][p]["top"]
        for m in on["models"]
        for p in on["models"][m]["photos"]
    )
    ok = on["detected"] and same
    if not ok:
        sys.stderr.write("no detections, or mapped and unmapped results differ\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
