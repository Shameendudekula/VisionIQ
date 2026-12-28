import os
import platform
import resource
import statistics
import time
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from visioniq.ml.catalogue import CLS, DET, TASKS, available, checkpoint

Json = dict[str, Any]


@lru_cache(maxsize=2)
def load(key: str, *, live: bool = False) -> tuple[Any, Any, list[str]]:
    import torch
    from torchvision.models import ResNet50_Weights, resnet50
    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_V2_Weights,
        fasterrcnn_resnet50_fpn_v2,
    )

    if not available(key):
        raise ValueError("Missing or invalid weights")
    weights: Any
    if key == DET:
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        net = fasterrcnn_resnet50_fpn_v2(
            weights=None,
            weights_backbone=None,
            box_score_thresh=0.0,
            min_size=192 if live else 800,
            max_size=320 if live else 1333,
            rpn_post_nms_top_n_test=16 if live else 1000,
        )
    else:
        weights = ResNet50_Weights.DEFAULT
        net = resnet50(weights=None)
    path = checkpoint(key)
    if os.environ.get("VISIONIQ_MODEL_MMAP", "1") == "1":
        # Map the verified checkpoint read-only and let the parameters use those pages
        # (copy-on-write, never written during inference): every ML process that loads the same
        # file shares one copy in the page cache instead of holding a private copy each.
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        net.load_state_dict(state, assign=True)
    else:
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval(), weights.transforms(), weights.meta["categories"]


def infer(
    image: Image.Image,
    key: str,
    threshold: float,
    k: int = 5,
    *,
    live: bool = False,
    track_candidates: list[Json] | None = None,
) -> tuple[Json, Image.Image, Json]:
    task = TASKS[key]
    start = time.perf_counter()
    if task in ("detection", "classification"):
        import torch

        model, transform, labels = load(DET if key == DET else CLS, live=live)
        tensor = transform(image).unsqueeze(0)
        if key == "resnet50-flip":
            tensor = torch.cat((tensor, tensor.flip(-1)))
        before = time.perf_counter()
        # Each worker process executes one task at a time. Discard low-score
        # proposals before NMS, then validate the requested cutoff on output.
        if key == DET:
            cutoff = min(0.1, threshold) if track_candidates is not None else threshold
            model.roi_heads.score_thresh = max(0.0, cutoff - 1e-7)
        with torch.inference_mode():
            pred = model(tensor)
        after = time.perf_counter()
        out = image.copy()
        if key == DET:
            rows = []
            draw = ImageDraw.Draw(out)
            p = pred[0]
            for box, s, i in zip(
                p["boxes"].tolist(), p["scores"].tolist(), p["labels"].tolist(), strict=True
            ):
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                row = dict(box=box, label=labels[i], score=s, label_id=i)
                if track_candidates is not None:
                    track_candidates.append(row)
                if s < threshold:
                    continue
                rows.append(row)
                draw.rectangle(box, outline="#00ffbb", width=3)
                draw.text(
                    (box[0], box[1]), f"{labels[i]} {s:.2f}", stroke_width=2, stroke_fill="black"
                )
            result: Json = dict(detections=rows, count=len(rows))
        else:
            scores, indices = torch.softmax(pred, dim=1).mean(0).topk(k)
            result = dict(
                predictions=[
                    dict(label=labels[int(i)], label_id=int(i), score=float(s))
                    for i, s in zip(indices, scores, strict=True)
                ]
            )
    else:
        small = image.copy()
        small.thumbnail((640, 640))
        rgb = np.asarray(small, dtype=np.float32)
        before = time.perf_counter()
        if task == "segmentation":
            n = int(key[-1])
            pixels = rgb.reshape(-1, 3)
            sample = pixels[:: max(1, len(pixels) // 12000)]
            centers = [sample[0]]
            for _ in range(n - 1):
                dist = np.min(((sample[:, None] - np.array(centers)) ** 2).sum(2), axis=1)
                centers.append(sample[dist.argmax()])
            for _ in range(10):
                cluster = ((sample[:, None] - np.array(centers)) ** 2).sum(2).argmin(1)
                centers = [
                    sample[cluster == i].mean(0) if (cluster == i).any() else c
                    for i, c in enumerate(centers)
                ]
            mask = (
                ((pixels[:, None] - np.array(centers)) ** 2).sum(2).argmin(1).reshape(rgb.shape[:2])
            )
            after = time.perf_counter()
            palette = ["#11cfa8", "#fb7292", "#e9ac28", "#5f8afa", "#b678fa", "#19bde6"]
            indexed = Image.fromarray(mask.astype("uint8")).resize(
                image.size, Image.Resampling.NEAREST
            )
            counts = indexed.histogram()
            result = dict(
                regions=[
                    dict(
                        label="#" + bytes(c.astype("uint8")).hex(),
                        color=palette[i],
                        pixels=counts[i],
                    )
                    for i, c in enumerate(centers)
                    if counts[i]
                ]
            )
            indexed.putpalette(bytes.fromhex("".join(c[1:] for c in palette)))
            out = indexed.convert("RGB")
        else:
            reference = (
                np.asarray(small.filter(ImageFilter.GaussianBlur(radius=6)))
                if key == "local-contrast"
                else np.median(rgb, axis=(0, 1))
            )
            heat = np.abs(rgb - reference).max(2) / 255
            score = float(np.quantile(heat, 0.995))
            after = time.perf_counter()
            gray = Image.fromarray((heat * 255).astype("uint8"))
            out = ImageOps.colorize(gray, "#12152a", "#ffee75", "#ec3955").resize(image.size)
            ys, xs = np.where(heat >= threshold)
            bounds = None
            if len(xs):
                bounds = [
                    int(xs.min() * image.width / small.width),
                    int(ys.min() * image.height / small.height),
                    int((xs.max() + 1) * image.width / small.width),
                    int((ys.max() + 1) * image.height / small.height),
                ]
            result = dict(
                method=key,
                threshold=threshold,
                exceedance_bounds=bounds,
                score=score,
                anomalous=score >= threshold,
                fraction=float((heat >= threshold).mean()),
            )
    end = time.perf_counter()
    return (
        dict(task=task, **result),
        out,
        dict(
            pre_ms=(before - start) * 1000,
            inference_ms=(after - before) * 1000,
            post_ms=(end - after) * 1000,
            total_ms=(end - start) * 1000,
        ),
    )


def benchmark(
    image: Image.Image,
    keys: list[str],
    options: Json,
    threshold: float,
    progress: Callable[[int], None],
) -> Json:
    runs = []
    total = options["warmup"] + options["iterations"]
    for index, key in enumerate(keys):
        samples = []
        cpu = 0.0
        for i in range(total):
            progress(int((index * total + i) * 100 / (total * len(keys))))
            begin = time.process_time()
            result, _, times = infer(image, key, threshold, options["top_k"])
            if i >= options["warmup"]:
                cpu += time.process_time() - begin
                samples.append(times)
        lat = [x["inference_ms"] for x in samples]
        runs.append(
            dict(
                model=key,
                output=result,
                samples=samples,
                mean_ms=statistics.mean(lat),
                median_ms=statistics.median(lat),
                p90_ms=float(np.percentile(lat, 90)),
                p95_ms=float(np.percentile(lat, 95)),
                fps=1000 / statistics.mean(s["total_ms"] for s in samples),
                cpu_seconds=cpu,
                peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        )
    return dict(
        runs=runs,
        platform=platform.platform(),
        architecture=platform.machine(),
        iterations=options["iterations"],
        warmup=options["warmup"],
        threshold=threshold,
        threads=os.getenv("OMP_NUM_THREADS"),
        cpu_count=os.cpu_count(),
        python=platform.python_version(),
        size=image.size,
    )
