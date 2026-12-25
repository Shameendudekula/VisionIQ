"""Region features from the approved Faster R-CNN network, with no weight changes."""

from typing import Any

from PIL import Image

from visioniq.ml.catalogue import DET


def regions(image: Image.Image, targets: list[list[int]] | None = None) -> dict[str, Any]:
    """Run the same live RPN. Pool target regions separately, strictly for training."""
    import torch

    from visioniq.ml.analysis import load

    model, transform, _ = load(DET, live=True)
    roi = model.roi_heads
    with torch.inference_mode():
        images, _ = model.transform([transform(image)])
        h, w = images.image_sizes[0]
        features = model.backbone(images.tensors)
        proposals, _ = model.rpn(images, features)
        factor = torch.tensor([image.width / w, image.height / h] * 2)

        def pool(boxes: Any) -> Any:
            return roi.box_head(roi.box_roi_pool(features, [boxes], images.image_sizes))

        hidden = pool(proposals[0])
        logits, deltas = roi.box_predictor(hidden)
        # Keep the original detector output for paired evaluation.
        boxes, scores, labels = roi.postprocess_detections(
            logits, deltas, proposals, images.image_sizes
        )
        result = {
            "boxes": (proposals[0] * factor).numpy(),
            "features": torch.nn.functional.normalize(hidden).numpy(),
            "original": torch.cat(
                (boxes[0] * factor, scores[0][:, None], labels[0][:, None]), dim=1
            ).numpy(),
        }
        if targets:
            gt = torch.tensor(targets, dtype=torch.float32) / factor
            result["targets"] = torch.nn.functional.normalize(pool(gt)).numpy()
        return result
