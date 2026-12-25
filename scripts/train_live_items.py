"""Train only on generated objects, choose on validation, score test once."""

import csv
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from visioniq.ml.generated_items import FILENAME, LABELS, fit, overlap, pack, read_bank
from visioniq.ml.registry import COCO_CLASS_NAMES


def groups(folder, split):
    with np.load(folder / f"{split}.npz", allow_pickle=False) as data:
        if tuple(data["labels"]) != LABELS:
            raise ValueError("Label mismatch")
        t, b, x, ids, raw, gt = (
            data[k] for k in ("truth", "boxes", "features", "scenes", "original", "gt")
        )
    for i in np.unique(t[:, 0]):
        selected = ids == i
        yield (
            t[t[:, 0] == i, 1:],
            b[selected],
            x[selected],
            raw[raw[:, 0] == i, 1:],
            gt[t[:, 0] == i] if len(gt) else None,
        )


def training_rows(folder):
    rows = []
    for truth, boxes, features, _, gt in groups(folder, "train"):
        matches = np.array([overlap(obj[1:], boxes) for obj in truth])
        for obj, target, ious in zip(truth, gt, matches, strict=True):
            rows.append(np.r_[obj[0], target])
            if len(ious) and ious.max() >= 0.5:
                rows.append(np.r_[obj[0], features[ious.argmax()]])
        for negative in features[matches.max(axis=0) < 0.25][:4]:
            rows.append(np.r_[-1, negative])
    return np.array(rows, dtype=np.float32)


def totals(counts):
    tp, fp, fn = map(int, counts.sum(axis=0))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "f05": 5 * tp / max(1, 5 * tp + 4 * fp + fn),
    }


def evaluate(scenes, model=None):
    counts = np.zeros((len(LABELS), 3), dtype=int)
    covered = 0
    for truth, boxes, features, raw, _ in scenes:
        for obj in truth:
            covered += int(np.any(overlap(obj[1:], boxes) >= 0.5))
        if model is not None:
            detections = model.detect(boxes, features)
        else:
            detections = [
                {"box": b[:4], "label": COCO_CLASS_NAMES[int(b[5])], "score": b[4]}
                for b in raw
                if b[4] >= 0.75 and COCO_CLASS_NAMES[int(b[5])]
            ]
        unmatched = np.ones(len(truth), dtype=bool)
        for d in detections:
            label = LABELS.index(d["label"])
            ious = overlap(np.array(d["box"]), truth[:, 1:])
            hits = ious * unmatched * (truth[:, 0] == label)
            if hits.max() >= 0.5:
                counts[label, 0] += 1
                unmatched[hits.argmax()] = False
            else:
                counts[label, 1] += 1
        for obj in truth[unmatched]:
            counts[int(obj[0]), 2] += 1
    return {
        "all": totals(counts),
        "common": totals(counts[:80]),
        "additional": totals(counts[80:]),
        "proposal_coverage_count": covered,
        "per_label": dict(zip(LABELS, counts.tolist(), strict=True)),
    }


def main(folder):
    rows = training_rows(folder)
    validation = list(groups(folder, "validation"))
    candidates = []
    for reg in (0.1, 1.0, 3.0):
        base = fit(rows, reg, 0.2, 0.05)
        for floor in (0.08, 0.12, 0.16, 0.2, 0.25, 0.3, 0.4, 0.5):
            for margin in (0.025, 0.06, 0.1):
                config = {"regularization": reg, "minimum": floor, "margin": margin}
                result = evaluate(
                    validation, replace(base, minimum=floor, margin=margin)
                )["all"]
                candidates.append({"config": config, "metrics": result})
    winner = max(
        candidates, key=lambda x: (x["metrics"]["f05"], x["metrics"]["precision"])
    )
    bank = pack(rows, **winner["config"])
    path = folder / FILENAME
    with path.open("xb") as f:
        f.write(bank)
    frozen = read_bank(path)
    test = list(groups(folder, "test"))
    report = {
        "rows": len(rows),
        "background": int((rows[:, 0] == -1).sum()),
        "sha256": hashlib.sha256(bank).hexdigest(),
        "validation": winner,
        "grid": candidates,
        "raw_075": evaluate(test),
        "trained": evaluate(test, frozen),
    }
    with (folder / "evaluation.json").open("x") as f:
        json.dump(report, f, indent=2)
    with (folder / "per-label.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "label",
                "raw_tp",
                "raw_fp",
                "raw_fn",
                "trained_tp",
                "trained_fp",
                "trained_fn",
            ]
        )
        for name in LABELS:
            writer.writerow(
                [
                    name,
                    *report["raw_075"]["per_label"][name],
                    *report["trained"]["per_label"][name],
                ]
            )
    del report["grid"]
    for key in ("raw_075", "trained"):
        del report[key]["per_label"]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
