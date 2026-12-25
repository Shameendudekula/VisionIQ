"""A frozen, normalized ResNet-50 descriptor for one camera crop."""

from time import perf_counter
from typing import Any

from PIL.Image import Image

from visioniq.ml.analysis import load
from visioniq.ml.catalogue import CLS


def describe_crop(image: Image) -> dict[str, Any]:
    import torch

    start = perf_counter()
    model, transform, labels = load(CLS)
    # Reuse one forward pass for a named class check and reference matching.
    extractor = torch.nn.Sequential(*list(model.children())[:-1]).eval()
    with torch.inference_mode():
        tensor = transform(image).unsqueeze(0)
        before = perf_counter()
        values = extractor(tensor).flatten()
        scores, indices = torch.softmax(model.fc(values), dim=0).topk(2)
        after = perf_counter()
        norm = torch.linalg.vector_norm(values)
        if values.numel() != 2048 or not torch.isfinite(norm) or norm <= 0:
            raise ValueError("Invalid camera descriptor")
        vector = (values / norm).tolist()
    return {
        "embedding": vector,
        "prediction": {
            "label": labels[int(indices[0])],
            "score": float(scores[0]),
            "margin": float(scores[0] - scores[1]),
        },
        "pre_ms": (before - start) * 1000,
        "inference_ms": (after - before) * 1000,
        "post_ms": (perf_counter() - after) * 1000,
    }
