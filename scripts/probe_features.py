"""Offline feasibility probe using the existing ResNet-50, with synthetic images only."""

import json

import torch
from PIL import Image, ImageDraw

from visioniq.ml.analysis import load
from visioniq.ml.catalogue import CLS, available


def specimen(shift: int, damaged: bool = False) -> Image.Image:
    image = Image.new("RGB", (320, 320), "#374151")
    draw = ImageDraw.Draw(image)
    draw.ellipse((54 + shift, 54, 266 + shift, 266), fill="#cbd5e1")
    draw.ellipse((107 + shift, 107, 213 + shift, 213), fill="#374151")
    if damaged:
        draw.rectangle((212, 136, 278, 191), fill="#374151")
    return image


@torch.inference_mode()
def probe() -> None:
    if not available(CLS):
        raise RuntimeError("The verified local ResNet-50 is required")
    model, transform, _ = load(CLS)
    extractor = torch.nn.Sequential(*list(model.children())[:-2]).eval()
    samples = [specimen(i) for i in (-4, -2, 0, 2, 4, 1)] + [specimen(1, True)]
    batch = torch.stack([transform(image) for image in samples])
    features = extractor(batch)
    if features.shape != (7, 2048, 7, 7) or not torch.isfinite(features).all():
        raise ValueError("Unexpected feature output")
    vectors = torch.nn.functional.normalize(features.mean(dim=(2, 3)), dim=1)
    reference = torch.nn.functional.normalize(vectors[:5].mean(dim=0), dim=0)
    scores = 1 - vectors @ reference
    repeat = extractor(batch)
    torch.testing.assert_close(features, repeat)
    print(
        json.dumps(
            {
                "feature_shape": list(features.shape),
                "reference_count": 5,
                "cosine_distances": scores.tolist(),
                "probe_order": [
                    "five intact references",
                    "translated intact",
                    "translated with cutout",
                ],
                "max_repeat_delta": float((features - repeat).abs().max()),
            }
        )
    )


if __name__ == "__main__":
    probe()
