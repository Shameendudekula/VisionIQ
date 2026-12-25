"""The model registry: every model VisionIQ may run, with its verified weights and licence
(docs/model-registry.md; ADR-0004, ADR-0011).

Only the owner-approved models are listed: RF-DETR Nano and Small, COCO-trained, for
**development and technical evaluation only** (ADR-0004, decision 3). Adding a model needs an
owner decision and the checklist in docs/model-registry.md.

Weights provenance: the files are those ``rfdetr`` 1.12.1 publishes
(``rfdetr/assets/model_weights.py``), downloaded over HTTPS on 2026-11-28, checked against the MD5
that package records, and pinned here by size and SHA-256. They are cached under VisionIQ's own
file names, which ``rfdetr`` cannot map to a download URL. Class ids are COCO category ids
(1-90; the ten unused ids are empty strings), cross-checked against both the COCO val2017
annotations and ``rfdetr.assets.coco_classes``.
"""

from typing import Final

from visioniq.ml.types import (
    DEVELOPMENT_ONLY,
    InferenceParams,
    ModelSpec,
    Task,
    WeightsSource,
)

COCO_CLASS_NAMES: Final[tuple[str, ...]] = (
    "",
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "",
    "backpack",
    "umbrella",
    "",
    "",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "",
    "dining table",
    "",
    "",
    "toilet",
    "",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)

_LICENSE: Final = (
    "Code: Apache-2.0 (rfdetr 1.12.1). Weights: Apache-2.0 (Roboflow). Training data: Objects365 "
    "pre-training (no published licence), COCO 2017 fine-tuning (annotations CC BY 4.0, Flickr "
    "images), DINOv2 backbone (LVD-142M). Provenance not cleared: development and technical "
    "evaluation only (ADR-0004 decision 3)."
)

REGISTRY: Final[dict[str, ModelSpec]] = {
    "detect-rfdetr-nano-coco": ModelSpec(
        key="detect-rfdetr-nano-coco",
        task=Task.DETECTION,
        display_name="RF-DETR Nano (COCO)",
        framework="rfdetr",
        framework_version="1.12.1",
        variant="nano",
        license=_LICENSE,
        approved_use=DEVELOPMENT_ONLY,
        weights=WeightsSource(
            url="https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth",
            sha256="d8d6b9ee57d4d0ed2b1f305163624712a0532cb7bce0c747317984fc5457440d",
            filename="detect-rfdetr-nano-coco.pth",
            size_bytes=366_287_238,
        ),
        input_size=384,
        class_names=COCO_CLASS_NAMES,
        default_params=InferenceParams(confidence=0.5),
    ),
    "detect-rfdetr-small-coco": ModelSpec(
        key="detect-rfdetr-small-coco",
        task=Task.DETECTION,
        display_name="RF-DETR Small (COCO)",
        framework="rfdetr",
        framework_version="1.12.1",
        variant="small",
        license=_LICENSE,
        approved_use=DEVELOPMENT_ONLY,
        weights=WeightsSource(
            url="https://repo.roboflow.com/rfdetr/small_coco/checkpoint_best_regular.pth",
            sha256="d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33",
            filename="detect-rfdetr-small-coco.pth",
            size_bytes=386_045_550,
        ),
        input_size=512,
        class_names=COCO_CLASS_NAMES,
        default_params=InferenceParams(confidence=0.5),
    ),
}
