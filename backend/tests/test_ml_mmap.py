"""Memory-mapped checkpoint loading (``VISIONIQ_MODEL_MMAP``, the consolidated ML runtime).

Needs torch and the verified torchvision checkpoints in ``VISIONIQ_MODEL_CACHE``; skipped
otherwise (the CI backend job installs no torch). Pins that mapped loading gives bit-identical
predictions to the original loader for every model configuration, and that the mapped weights
are never written by inference (the pages stay shared). Sharing itself is measured, not
asserted here: docs/cloud-deployment.md.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="needs the ML environment")

from PIL import Image  # noqa: E402

from visioniq.ml import analysis  # noqa: E402
from visioniq.ml.catalogue import CLS, DET, available, checkpoint  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (available(DET) and available(CLS)), reason="needs the verified checkpoints"
)
CONFIGS = [(DET, False), (DET, True), (CLS, False)]


def _image() -> Image.Image:
    rng = np.random.default_rng(7)
    return Image.fromarray((rng.random((360, 480, 3)) * 255).astype("uint8"))


def _predict(monkeypatch: pytest.MonkeyPatch, mmap: str) -> dict[tuple[str, bool], object]:
    monkeypatch.setenv("VISIONIQ_MODEL_MMAP", mmap)
    analysis.load.cache_clear()
    out: dict[tuple[str, bool], object] = {}
    image = _image()
    for key, live in CONFIGS:
        model, transform, _ = analysis.load(key, live=live)
        if key == DET:
            model.roi_heads.score_thresh = 0.0
        with torch.inference_mode():
            out[(key, live)] = model(transform(image).unsqueeze(0))
    analysis.load.cache_clear()
    return out


def test_mapped_weights_give_identical_predictions(monkeypatch: pytest.MonkeyPatch) -> None:
    plain, mapped = _predict(monkeypatch, "0"), _predict(monkeypatch, "1")
    for config in CONFIGS:
        a, b = plain[config], mapped[config]
        if config[0] == DET:
            assert isinstance(a, list) and isinstance(b, list)
            for field in ("boxes", "scores", "labels"):
                assert torch.equal(a[0][field], b[0][field]), (config, field)
        else:
            assert torch.equal(a, b), config  # type: ignore[arg-type]


def test_mapped_weights_are_unchanged_by_inference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VISIONIQ_MODEL_MMAP", "1")
    analysis.load.cache_clear()
    model, transform, _ = analysis.load(CLS)
    weight = model.conv1.weight
    reference = torch.load(checkpoint(CLS), map_location="cpu", weights_only=True)
    with torch.inference_mode():
        model(transform(_image()).unsqueeze(0))
    assert torch.equal(weight, reference["conv1.weight"])
    analysis.load.cache_clear()
