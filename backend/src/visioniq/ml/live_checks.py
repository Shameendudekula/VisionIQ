"""Cross-check live labels that can be confused with everyday handheld objects."""

from typing import Any

from PIL import Image

from visioniq.ml.catalogue import CLS, DET, available

# Exact labels from the two approved catalogues. Notebook is a laptop class in ImageNet.
CORROBORATION = {"book": {"book jacket", "comic book"}, "hair drier": {"hand blower"}}
MAX_CHECKS = 2


def corroborated(label: str, predictions: list[dict[str, Any]]) -> bool:
    """Veto unrelated or weak votes. These thresholds are heuristics, not probabilities."""
    return any(
        p["label"] in CORROBORATION[label]
        and p["score"] >= 0.05
        and p["score"] >= predictions[0]["score"] * 0.5
        for p in predictions[:3]
    )


def detect_frame(image: Image.Image, threshold: float) -> tuple[dict[str, Any], dict[str, float]]:
    from visioniq.ml.analysis import infer

    result, _, timings = infer(image, DET, threshold, live=True)
    kept = []
    checked = 0
    for detection in result["detections"]:
        label = detection["label"]
        if label in CORROBORATION:
            # Detector rows are score ordered. Cap the extra CPU work even at a low threshold.
            if checked >= MAX_CHECKS or not available(CLS):
                continue
            left, top, right, bottom = (round(v) for v in detection["box"])
            if min(right - left, bottom - top) < 8:
                continue
            checked += 1
            # Preserve the whole object through the classifier's resize and center crop.
            region = image.crop((left, top, right, bottom))
            # Bound padding even for extreme aspect ratios inside the pixel budget.
            region.thumbnail((384, 384))
            side = round(max(region.size) * 1.15)
            crop = Image.new("RGB", (side, side), (124, 116, 104))
            offset = ((side - region.width) // 2, (side - region.height) // 2)
            crop.paste(region, offset)
            vote, _, extra = infer(crop, CLS, 0.0, k=3)
            for key in ("pre_ms", "inference_ms", "post_ms", "total_ms"):
                timings[key] += extra[key]
            if not corroborated(label, vote["predictions"]):
                continue
        kept.append(detection)
    result["unconfirmed"] = len(result["detections"]) - len(kept)
    result["detections"] = kept
    result["count"] = len(kept)
    return result, timings
