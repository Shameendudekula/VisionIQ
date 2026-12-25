"""Generated reference data stays separate from personal matching and neural checkpoints."""

import numpy as np
import pytest

from visioniq.ml import generated_items as items


def examples():
    n = len(items.LABELS)
    return np.column_stack(
        (np.arange(-1, n, dtype=np.float32), np.eye(n + 1, items.WIDTH, dtype=np.float32))
    )


def test_train_calibrate_and_reject_lookalikes(tmp_path):
    rows = examples()
    path = tmp_path / items.FILENAME
    path.write_bytes(items.pack(rows, 0.1, 0.5, 0.025))
    model = items.read_bank(path)
    assert len(set(items.LABELS)) == 84
    assert items.LABELS[-4:] == ("sunscreen", "headset", "wrapper", "tweezers")
    boxes = np.array([[0, 0, 20, 20]], dtype=np.float32)
    assert not model.detect(boxes, rows[:1, 1:])
    for row, name in zip(rows[1:], items.LABELS, strict=True):
        assert model.detect(boxes, row[None, 1:])[0]["label"] == name
    ambiguous = (rows[1:2, 1:] + rows[2:3, 1:]) / np.sqrt(2)
    assert not model.detect(boxes, ambiguous)
    assert not model.detect(boxes, rows[1:2, 1:] * 0.1)
    # A negative indistinguishable from class zero must suppress that label.
    rows[0, 1:] = rows[1, 1:]
    model = items.fit(rows, 0.1, 0.5, 0.025)
    assert not model.detect(boxes, rows[1:2, 1:])
    assert model.detect(boxes, rows[2:3, 1:])[0]["label"] == items.LABELS[1]


def test_region_duplicates_and_bad_inputs():
    rows = examples()
    model = items.fit(rows, 0.1, 0.5, 0.025)
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]], dtype=np.float32)
    assert len(model.detect(boxes, rows[1:4, 1:])) == 2
    assert model.detect(boxes[:0], rows[:0, 1:]) == []
    with pytest.raises(ValueError):
        model.detect(boxes, rows[1:3, 1:])
    with pytest.raises(ValueError):
        model.detect(boxes, np.full((3, items.WIDTH), np.nan))


def test_invalid_features_fail_closed(tmp_path):
    rows = examples()
    path = tmp_path / items.FILENAME
    raw = items.pack(rows, 0.1, 0.5, 0.025)
    for data in (raw[:-1], raw + b"X", b"x" + raw[1:], raw[:-1] + b"z"):
        path.write_bytes(data)
        with pytest.raises(ValueError):
            items.read_bank(path)
    for invalid in (rows[1:], rows[:-1], rows[:, 1:], rows.flatten()):
        with pytest.raises(ValueError):
            items.fit(invalid, 0.1, 0.5, 0.025)
    for invalid_value in (0, np.nan, np.inf):
        rows[0, 1] = invalid_value
        with pytest.raises(ValueError):
            items.fit(rows, 0.1, 0.5, 0.025)
