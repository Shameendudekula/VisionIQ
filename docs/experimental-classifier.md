# Experimental 84-category classifier ("Trained objects")

**Status: experimental.** Every number on this page comes from procedurally generated drawings. None of them measures accuracy on photographs or on a physical camera.

The Live detection page has an optional **Trained objects** mode. It reuses the pinned Faster R-CNN checkpoint to propose up to 16 regions per frame, takes the 1,024-dimensional feature of each region, and scores it with a regularized linear (ridge) classifier. The classifier covers the 80 COCO categories plus four extra labels: sunscreen, headset, wrapper and tweezers. The two neural checkpoints are never modified. The classifier is fitted in memory from a reference data file each time a worker process starts.

Without the data file the rest of VisionIQ works normally. Requests for this mode return HTTP 409 (`Generated training data unavailable`), and the model catalogue lists no extra labels.

## Provenance

| Item | Source |
|---|---|
| Training images | Drawn locally by [`scripts/generate_live_items.py`](../scripts/generate_live_items.py) with Pillow. No external photos, datasets or downloaded images. Fixed seeds (`viq-objects-v1/<split>`) |
| Splits | 336 training, 84 validation and 168 test scenes, four objects per scene. The same drawing templates appear in every split. Exact duplicate scenes are rejected |
| Region features | [`scripts/encode_live_regions.py`](../scripts/encode_live_regions.py), run inside the live-worker image with the pinned Faster R-CNN checkpoint |
| Classifier fit and evaluation | [`scripts/train_live_items.py`](../scripts/train_live_items.py). It trains on the training split, picks settings on validation (maximizing F0.5), then scores the test split once |
| Runtime loader | [`backend/src/visioniq/ml/generated_items.py`](../backend/src/visioniq/ml/generated_items.py) |
| Reference build | Built on 25 December 2026 with the live-worker image before its upgrade to Pillow 13.0.0 (Pillow 12.3.0; otherwise identical packages). `generated-regions-v1.data`: 15,277,375 bytes, SHA-256 `effc0250ad6f90defb80f37adf49cdf2ae3931c2d15c4f6d9c7f2a2264b1eb3b`, 3,726 rows (1,184 background), regularization 0.1, minimum response 0.5, minimum margin 0.025 |
| Reference evaluation | [`docs/benchmarks/evaluation.json`](benchmarks/evaluation.json), [`per-label.csv`](benchmarks/per-label.csv) and [`single-object.json`](benchmarks/single-object.json) |

The data file is **not** committed. Its feature rows are computed by the pretrained COCO detector, so the same unresolved terms apply to it as to the checkpoints (see [licensing](licensing.md)). Build it yourself with the steps below.

### File integrity

The file starts with the header `VIQ-ROI-1 <detector SHA-256> <84 comma-separated labels>`, followed by the SHA-256 of the payload and then the payload itself (three float32 settings plus float32 rows of label and 1,024 features). The loader refuses a file that:

- was built for a different detector checkpoint or label list,
- has a payload checksum mismatch,
- is a symbolic link, or
- exceeds the size limit.

The installer additionally requires the whole-file SHA-256 that you pass on the command line.

## Build, verify and install

Prerequisites: a running stack started as described in the [deployment guide](deployment.md), with both checkpoints imported. Run from the repository root in the shell that holds your `COMPOSE_PROJECT_NAME` and port settings. Use a new, empty output directory outside the repository. The scripts refuse to overwrite existing outputs.

```sh
set -e
DC="docker compose -f docker-compose.yml -f docker-compose.dev.yml"
out="$(cd .. && pwd)/visioniq-classifier-$(date +%Y%m%d-%H%M%S)"
mkdir "$out"

# 1. Generate scenes and extract region features (CPU, several minutes).
$DC run --rm --no-deps -T -v "$out:/output" -v "$PWD/scripts:/experiment:ro" \
  live-worker python /experiment/encode_live_regions.py

# 2. Fit, select on validation, score the test split once. Writes the data file,
#    evaluation.json and per-label.csv.
$DC run --rm --no-deps -T -v "$out:/output" -v "$PWD/scripts:/experiment:ro" \
  live-worker python /experiment/train_live_items.py /output

# 3. Check the digest recorded by the trainer against the file itself.
digest=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["sha256"])' "$out/evaluation.json")
shasum -a 256 "$out/generated-regions-v1.data"
echo "expected $digest"

# 4. Install into the shared model volume. Refuses a checksum mismatch and never overwrites.
$DC exec -T live-worker python -c "$(cat scripts/install_live_regions.py)" "$digest" \
  < "$out/generated-regions-v1.data"

# 5. Confirm the API and the frame worker see the same file.
$DC exec -T api sha256sum /models/generated-regions-v1.data
$DC exec -T live-worker sha256sum /models/generated-regions-v1.data
```

Both checksums in step 5 must equal `$digest`. Then open Live detection, stop the camera, select **Trained objects** and start again.

To replace an installed file, you must first remove `/models/generated-regions-v1.data` from the model volume yourself. The installer will not do it.

### Reproducibility check

On 25 December 2026 these steps were run from this repository against the arm64 live-worker image (torchvision 0.24.0 CPU).

- **With Pillow 12.3.0** (the image used for the reference build), encoding took 155 seconds and produced 588 unique scenes. The rebuilt `generated-regions-v1.data` matched the reference SHA-256 `effc0250…b3b` byte for byte, and `evaluation.json` and `per-label.csv` were byte-identical to the copies in `docs/benchmarks/`.
- **With Pillow 13.0.0** (the version this repository now pins), two independent builds produced the same file, SHA-256 `a766f85b03363bc40669ad051c8bf4c73309677aa6fe10bfe8acf8e61781fbb7` (15,269,175 bytes, 3,724 rows, 1,185 background). It differs from the reference because Pillow draws the training scenes. Pillow was the only package that differed between the two images. Validation selected the same settings. On the test split, Trained objects found 526 objects with 11 false detections and 146 misses (precision 97.9%, recall 78.3%), against 524, 11 and 148 for the reference build. The raw-detector baseline was unchanged.
- With the identical reference file already installed, the installer verified it and changed nothing.
- A copy with one byte altered was refused with `Reference data checksum mismatch`.
- The installer also refuses a Pillow 13.0.0 build when you pass the reference digest. Pass the digest from your own `evaluation.json`, as in step 4.

Other CPU architectures or library versions may produce different floating-point features and therefore a different digest. In that case, use the digest recorded in your own `evaluation.json` and review your own evaluation results.

## Synthetic evaluation (reference build)

A detection counts as correct when it overlaps an unused ground-truth box of the same label with an intersection over union of at least 0.5. Frames are scored individually, before the browser's two-frame display filter. The raw baseline is the unmodified detector at a 0.75 score cutoff. It has no labels for the four added classes.

| Detector on 672 drawn test objects | Correct | False detections | Missed | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Raw Faster R-CNN (0.75 cutoff) | 113 | 66 | 559 | 63.1% | 16.8% |
| Trained objects | 524 | 11 | 148 | 97.9% | 78.0% |

- On the 640 test objects in the original 80 categories, Trained objects found 509.
- In 80 cases no region proposal reached the required overlap, so no classifier could have found them.
- It missed all eight bear drawings.
- Eight test instances per class are far too few to establish per-class reliability.
- The comparison strongly favours the drawing classifier: the detector was trained on photographs, and the classifier was trained on drawings made from the same templates as the test set.

**Single-object challenge.** 84 large, centred drawings (one per category) and 16 empty backgrounds went through both live modes at 480 × 360. One frame per scene, with the standard book and hair-dryer checks and without the two-frame filter.

| Mode | Correct (of 84) | False detections | Detections on 16 empty backgrounds |
|---|---:|---:|---:|
| Standard detection | 22 | 18 | 0 |
| Trained objects | 51 | 0 | 0 |

Of the four added categories, Trained objects found only the headset. With different framing, the same templates gave very different recall. Re-running this challenge on 25 December 2026 against the Pillow 13.0.0 images, with the reference data installed, gave the same counts.

## Limitations

- Accuracy on real photographs or a physical camera has not been measured.
- Scores are uncalibrated ranking values, so the interface hides them.
- An object can be missed entirely, or labelled wrongly.
- The mode uses the HTTP frame worker. WebSocket tracking is only available in **Detect common objects**.
- Holding an object up to the camera does not train the system. The personal item matcher is a separate feature.
