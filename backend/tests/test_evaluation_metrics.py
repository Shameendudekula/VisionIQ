"""The operating-point metric of ``scripts/evaluate_detector.py`` (batch B7), with hand-computed
cases. Regression for the bug found in the Nano smoke run: recall counted the ground truth of
images that were not evaluated, so a 20-image run reported recall of about 2 %.

The script imports PyTorch only inside ``main()``, so it can be loaded here without it."""

import importlib.util
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_detector.py"


@pytest.fixture(scope="module")
def evaluation() -> ModuleType:
    spec = importlib.util.spec_from_file_location("evaluate_detector", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    torch_before = "torch" in sys.modules  # other tests in this process may have loaded it
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert torch_before or "torch" not in sys.modules  # loading the script never imports it
    return module


def test_loading_the_script_never_imports_torch() -> None:
    # In a clean interpreter, so the result does not depend on what other tests imported.
    check = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('evaluate_detector', {str(SCRIPT)!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", check], capture_output=True, text=True, timeout=60, check=False
    )
    assert result.returncode == 0, result.stderr


def truth(
    *boxes: tuple[int, int, list[float]], crowd: tuple[int, int, list[float]] | None = None
) -> dict[str, Any]:
    annotations = [{"image_id": i, "category_id": c, "bbox": b, "iscrowd": 0} for i, c, b in boxes]
    if crowd:
        annotations.append(
            {"image_id": crowd[0], "category_id": crowd[1], "bbox": crowd[2], "iscrowd": 1}
        )
    return {"annotations": annotations}


def prediction(image_id: int, category_id: int, bbox: list[float], score: float) -> dict[str, Any]:
    return {"image_id": image_id, "category_id": category_id, "bbox": bbox, "score": score}


def test_only_evaluated_images_count_as_ground_truth(evaluation: ModuleType) -> None:
    ground_truth = truth((1, 1, [0, 0, 10, 10]), (2, 1, [0, 0, 10, 10]), (3, 1, [0, 0, 10, 10]))
    predictions = [prediction(1, 1, [0, 0, 10, 10], 0.9)]

    one_image = evaluation.operating_point(predictions, ground_truth, 0.25, [1])
    all_images = evaluation.operating_point(predictions, ground_truth, 0.25, [1, 2, 3])

    assert (one_image["precision"], one_image["recall"]) == (1.0, 1.0)
    assert all_images["recall"] == pytest.approx(1 / 3)


def test_matching_is_greedy_by_score_per_class_and_needs_iou_half(evaluation: ModuleType) -> None:
    ground_truth = truth((1, 1, [0, 0, 10, 10]), (1, 2, [20, 20, 10, 10]))
    predictions = [
        prediction(1, 1, [0, 0, 10, 10], 0.9),  # true positive
        prediction(1, 1, [0, 0, 10, 10], 0.8),  # duplicate: false positive
        prediction(1, 1, [20, 20, 10, 10], 0.7),  # right place, wrong class: false positive
        prediction(1, 2, [25, 20, 10, 10], 0.6),  # IoU 1/3 < 0.5: false positive
        prediction(1, 2, [20, 20, 10, 10], 0.1),  # below the threshold: ignored
    ]

    result = evaluation.operating_point(predictions, ground_truth, 0.25, [1])

    assert result["precision"] == pytest.approx(1 / 4)
    assert result["recall"] == pytest.approx(1 / 2)
    assert result["f1"] == pytest.approx(2 * 0.25 * 0.5 / 0.75)


def test_crowd_regions_are_not_positives(evaluation: ModuleType) -> None:
    ground_truth = truth((1, 1, [0, 0, 10, 10]), crowd=(1, 1, [50, 50, 40, 40]))
    result = evaluation.operating_point(
        [prediction(1, 1, [0, 0, 10, 10], 0.9)], ground_truth, 0.25, [1]
    )
    assert result["recall"] == 1.0


def test_no_predictions_and_no_truth_are_zero_not_errors(evaluation: ModuleType) -> None:
    result = evaluation.operating_point([], truth(), 0.25, [1])
    assert (result["precision"], result["recall"], result["f1"]) == (0.0, 0.0, 0.0)


def test_power_events_are_filtered_to_the_run_window(
    evaluation: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = "\n".join(
        [
            "2026-11-28 06:50:03 +0100 Sleep               \tEntering Sleep state",
            "2026-11-28 07:07:39 +0100 DarkWake            \tDarkWake from Deep Idle",
            "2026-11-28 07:30:00 +0100 Assertions          \tPID 1 Created",
            "2026-11-28 09:00:00 +0100 Wake                \tWake from Normal Sleep",
            "not a log line",
        ]
    )

    class Completed:
        stdout = log

    monkeypatch.setattr(evaluation.subprocess, "run", lambda *a, **k: Completed())
    events = evaluation.power_events(
        # 05:30-06:30 UTC = 06:30-07:30 +01:00, the time zone of the log lines
        datetime(2026, 11, 28, 5, 30, tzinfo=UTC),
        datetime(2026, 11, 28, 6, 30, tzinfo=UTC),
    )

    assert events == ["2026-11-28T06:50:03+01:00 Sleep", "2026-11-28T07:07:39+01:00 DarkWake"]
