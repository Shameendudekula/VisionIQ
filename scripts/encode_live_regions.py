"""Offline training data extraction in the existing ML worker."""

import hashlib
from pathlib import Path

import numpy as np
from generate_live_items import LABELS, SPLITS, scenes
from visioniq.ml.regions import regions


def main(folder: Path) -> None:
    seen = set()
    for split in SPLITS:
        rows, targets, proposals, features, original, indexes = [], [], [], [], [], []
        for i, (image, boxes) in enumerate(scenes(split)):
            digest = hashlib.sha256(image.tobytes()).digest()
            if digest in seen:
                raise RuntimeError("Duplicate scene")
            seen.add(digest)
            known = [list(box[1:]) for box in boxes] if split == "train" else None
            extracted = regions(image, known)
            rows.extend([[i, *b] for b in boxes])
            if known:
                targets.extend(extracted["targets"])
            proposals.extend(extracted["boxes"])
            features.extend(extracted["features"])
            indexes.extend([i] * len(extracted["boxes"]))
            original.extend([[i, *b] for b in extracted["original"] if b[4] >= 0.05])
            if i % 50 == 0:
                print(split, i, flush=True)
        with (folder / f"{split}.npz").open("xb") as f:
            np.savez(
                f,
                truth=np.array(rows),
                gt=np.array(targets),
                boxes=np.array(proposals),
                features=np.array(features),
                scenes=np.array(indexes),
                original=np.array(original),
                labels=np.array(LABELS),
            )
        print(split, len(rows), "objects", len(features), "proposals", flush=True)
    print("Unique scenes", len(seen))


if __name__ == "__main__":
    main(Path("/output"))
