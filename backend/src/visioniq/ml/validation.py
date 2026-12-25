"""The detection output contract (docs/model-registry.md, "Invariants"), enforced on every
prediction before anything downstream sees it:

- boxes are absolute pixels in the input image, clipped to it, with ``x2 > x1`` and ``y2 > y1``
  (a box with no area left after clipping is dropped and counted);
- scores are finite and in ``[0, 1]``; class ids are within the model's class range. An id inside
  the range that names no class (COCO's unused category ids) is a real model output with no usable
  class: it is dropped and counted, never stored (found in B7: Nano scores such slots near zero);
- boxes, scores and class ids have the same length.

A violation of the last two rules means the model or adapter is broken: it raises
:class:`InvalidPredictionError` and nothing is kept.
"""

import math
from collections.abc import Sequence

from visioniq.ml.errors import InvalidPredictionError
from visioniq.ml.types import Detection, DetectionOutput, Timings


def build_output(
    model_key: str,
    *,
    width: int,
    height: int,
    boxes: Sequence[Sequence[float]],
    scores: Sequence[float],
    class_ids: Sequence[int],
    class_names: Sequence[str],
    confidence: float,
    timings: Timings,
) -> DetectionOutput:
    if width <= 0 or height <= 0:
        raise InvalidPredictionError(model_key, "image_size")
    if not len(boxes) == len(scores) == len(class_ids):
        raise InvalidPredictionError(model_key, "length_mismatch")
    detections: list[Detection] = []
    dropped = unnamed = 0
    for box, raw_score, raw_class in zip(boxes, scores, class_ids, strict=True):
        if len(box) != 4:
            raise InvalidPredictionError(model_key, "box_shape")
        x1, y1, x2, y2 = (float(value) for value in box)
        score = float(raw_score)
        if not all(math.isfinite(value) for value in (x1, y1, x2, y2, score)):
            raise InvalidPredictionError(model_key, "non_finite")
        if not 0.0 <= score <= 1.0:
            raise InvalidPredictionError(model_key, "score_range")
        class_id = int(raw_class)
        if class_id != raw_class or not 0 <= class_id < len(class_names):
            raise InvalidPredictionError(model_key, "class_id")
        if score < confidence:
            continue
        if not class_names[class_id]:
            unnamed += 1
            continue
        x1, x2 = sorted((min(max(x1, 0.0), width), min(max(x2, 0.0), width)))
        y1, y2 = sorted((min(max(y1, 0.0), height), min(max(y2, 0.0), height)))
        if x2 <= x1 or y2 <= y1:
            dropped += 1
            continue
        detections.append(
            Detection(
                class_id=class_id,
                label=class_names[class_id],
                score=score,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
            )
        )
    detections.sort(key=lambda d: d.score, reverse=True)
    return DetectionOutput(
        width=width,
        height=height,
        detections=tuple(detections),
        timings=timings,
        dropped_degenerate=dropped,
        dropped_unnamed_class=unnamed,
    )
