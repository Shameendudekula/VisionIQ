from PIL import Image

from visioniq.ml import analysis, live_checks
from visioniq.ml.catalogue import CLS, DET
from visioniq.modules.model_catalog.labels import IMAGENET


def test_reject_unsupported_or_ambiguous_live_labels():
    assert "sunscreen" in IMAGENET and "headset" not in IMAGENET
    for label, terms in live_checks.CORROBORATION.items():
        assert terms.issubset(IMAGENET)
        for term in terms:
            assert live_checks.corroborated(label, [{"label": term, "score": 0.6}])
            assert not live_checks.corroborated(label, [{"label": term, "score": 0.01}])
        assert not live_checks.corroborated(label, [])
    assert not live_checks.corroborated(
        "book", [{"label": "sunscreen", "score": 0.65}, {"label": "book jacket", "score": 0.07}]
    )
    assert not live_checks.corroborated("hair drier", [{"label": "microphone", "score": 0.9}])


def test_confirmation_limits_work_retains_supported_labels_and_counts_time(monkeypatch):
    labels = ["book", "hair drier", "book", "clock"]
    calls = []

    def infer(image, key, threshold, **kwargs):
        calls.append(key)
        timings = dict(pre_ms=1, inference_ms=2, post_ms=1, total_ms=4)
        if key == DET:
            assert kwargs["live"] and threshold == 0.75
            rows = [{"label": label, "box": [2, 1, 44, 55], "score": 0.91} for label in labels]
            return {"detections": rows}, image, timings
        assert image.width == image.height and kwargs["k"] == 3
        vote = "sunscreen" if len(calls) == 2 else "hand blower"
        return {"predictions": [{"label": vote, "score": 0.71}]}, image, timings

    monkeypatch.setattr(analysis, "infer", infer)
    monkeypatch.setattr(live_checks, "available", lambda key: key == CLS)
    frame = Image.new("RGB", (96, 72))
    result, times = live_checks.detect_frame(frame, 0.75)
    assert [row["label"] for row in result["detections"]] == ["hair drier", "clock"]
    assert calls == [DET, CLS, CLS]
    assert result["count"] == result["unconfirmed"] == 2
    assert times == dict(pre_ms=3, inference_ms=6, post_ms=3, total_ms=12)
    calls.clear()
    monkeypatch.setattr(live_checks, "available", lambda _: False)
    result, _ = live_checks.detect_frame(frame, 0.75)
    assert calls == [DET]
    assert [row["label"] for row in result["detections"]] == ["clock"]
