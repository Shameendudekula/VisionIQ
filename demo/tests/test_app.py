"""The Streamlit page, driven headlessly with streamlit.testing.

Inference is replaced by recording fakes here so the interface logic (states, errors, threshold
filtering, reset) is tested on its own; test_models.py runs the real models.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest
import streamlit as st
from conftest import requires_weights
from streamlit.testing.v1 import AppTest
from visioniq_demo import models

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")
NOTICE = (
    "VisionIQ Public Demo — resource-optimized demonstration of the complete VisionIQ "
    "computer vision platform."
)
FAKE = models.DetectionResult(
    detections=(
        models.Detection("bus", 0.93, (10.0, 10.0, 300.0, 200.0)),
        models.Detection("car", 0.81, (320.0, 120.0, 600.0, 400.0)),
        models.Detection("car", 0.35, (600.0, 300.0, 700.0, 380.0)),
    ),
    timings={"pre_ms": 3.0, "inference_ms": 420.0, "post_ms": 2.0, "total_ms": 425.0},
    mode="fast",
)


class Calls:
    def __init__(self) -> None:
        self.detect: list[str] = []
        self.classify = 0


@pytest.fixture
def fake_models(monkeypatch: pytest.MonkeyPatch) -> Iterator[Calls]:
    calls = Calls()
    st.cache_resource.clear()
    monkeypatch.setattr(models, "configure_torch", lambda: 2)
    monkeypatch.setattr(models, "load_model", lambda key, gate, live=False: 12.0)

    def detect(
        image: object, threshold: float, gate: object, mode: str = "fast"
    ) -> models.DetectionResult:
        calls.detect.append(mode)
        return models.DetectionResult(FAKE.detections, FAKE.timings, mode)

    def classify(image: object, gate: object, k: int = 5) -> models.ClassificationResult:
        calls.classify += 1
        return models.ClassificationResult(
            predictions=(models.Prediction("tabby", 0.6), models.Prediction("tiger cat", 0.2)),
            timings=FAKE.timings,
        )

    monkeypatch.setattr(models, "detect", detect)
    monkeypatch.setattr(models, "classify", classify)
    yield calls
    st.cache_resource.clear()


def start() -> AppTest:
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    return app


def click(app: AppTest, label: str) -> AppTest:
    next(b for b in app.button if b.label == label).click().run()
    assert not app.exception
    return app


def markdown_text(app: AppTest) -> str:
    return "\n".join(m.value for m in app.markdown)


def test_landing_page_shows_notice_links_and_no_controls_without_an_image(
    fake_models: Calls,
) -> None:
    app = start()
    text = markdown_text(app)
    assert NOTICE in text
    for target in ("github.com/Shameendudekula/VisionIQ", "ARCHITECTURE.md", "portfolio-shameen"):
        assert target in text
    assert not [b for b in app.button if b.label == "Run detection"]
    assert fake_models.detect == []


def test_sample_detection_flow_and_instant_threshold_filter(fake_models: Calls) -> None:
    app = click(start(), "SUV and bus")
    click(app, "Run detection")
    assert fake_models.detect == ["fast"]
    assert app.success[0].value.startswith("Found 2 objects at or above 50%")
    objects = next(m for m in app.metric if m.label == "Objects")
    assert objects.value == "2"
    app.slider(key="threshold").set_value(0.3).run()
    assert app.success[0].value.startswith("Found 3 objects at or above 30%")
    app.slider(key="threshold").set_value(0.95).run()
    assert "No objects at or above 95%" in app.info[0].value
    assert fake_models.detect == ["fast"]  # filtering never re-ran the model


def test_detailed_mode_and_classification(fake_models: Calls) -> None:
    app = click(start(), "Two cats")
    app.segmented_control(key="mode").set_value("Detailed").run()
    click(app, "Run detection")
    assert fake_models.detect == ["detailed"]
    app.segmented_control(key="task").set_value("Classify image").run()
    click(app, "Run classification")
    assert fake_models.classify == 1
    assert app.success[0].value == "Top prediction: tabby (60.0%)."


def test_reset_clears_the_image_and_results(fake_models: Calls) -> None:
    app = click(click(start(), "Laptop desk"), "Run detection")
    assert app.success
    click(app, "Reset")
    assert "decoded" not in app.session_state
    assert "detection" not in app.session_state
    assert not app.success


def test_busy_server_shows_a_retry_message(
    fake_models: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    def busy(*args: object, **kwargs: object) -> None:
        raise models.BusyError("The demo is busy. Please try again in a few seconds.")

    monkeypatch.setattr(models, "detect", busy)
    app = click(click(start(), "Buffet table"), "Run detection")
    assert app.warning[0].value.startswith("The demo is busy")
    assert not app.success


def test_model_initialisation_failure_is_reported_and_retried(
    fake_models: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts = []

    def unavailable(key: str, gate: object, live: bool = False) -> float:
        attempts.append(key)
        raise models.ModelUnavailableError("The checkpoint could not be downloaded.")

    monkeypatch.setattr(models, "load_model", unavailable)
    app = click(click(start(), "SUV and bus"), "Run detection")
    assert "could not be downloaded" in app.error[0].value
    assert fake_models.detect == []
    click(app, "Run detection")  # failures are not cached: the load is attempted again
    assert len(attempts) == 2


def test_an_unexpected_inference_error_shows_no_details(
    fake_models: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("/secret/path/model.pth: tensor shape mismatch")

    monkeypatch.setattr(models, "detect", broken)
    app = click(click(start(), "SUV and bus"), "Run detection")
    assert app.error[0].value == "Inference failed for this image. Please try another image."
    assert "/secret" not in markdown_text(app)


def test_sessions_do_not_share_images_or_results(fake_models: Calls) -> None:
    first = click(click(start(), "SUV and bus"), "Run detection")
    second = start()
    assert "decoded" in first.session_state
    assert "decoded" not in second.session_state
    assert "detection" not in second.session_state


@requires_weights
def test_real_models_end_to_end() -> None:
    st.cache_resource.clear()
    app = click(start(), "SUV and bus")
    click(app, "Run detection")
    assert app.success, [e.value for e in app.error]
    labels = {row for row in app.dataframe[0].value["Label"]}
    assert {"bus", "car"} <= labels
    app.segmented_control(key="task").set_value("Classify image").run()
    click(app, "Run classification")
    assert app.success[0].value.startswith("Top prediction:")
