import hashlib
import os
from functools import lru_cache
from pathlib import Path

DET = "fasterrcnn-resnet50-fpn-v2"
CLS = "resnet50"
# The PyTorch release the checkpoints are validated with (the patch release, not the local tag).
TORCH_VERSION = "2.9.1"
TORCHVISION_VERSION = "0.24.1"
FILES = {DET: "fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth", CLS: "resnet50-11ad3fa6.pth"}
SHA256 = {
    FILES[DET]: "dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf",
    FILES[CLS]: "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca",
}
TASKS = {
    DET: "detection",
    CLS: "classification",
    "resnet50-flip": "classification",
    "rgb-kmeans-4": "segmentation",
    "rgb-kmeans-6": "segmentation",
    "local-contrast": "anomaly",
    "global-contrast": "anomaly",
}


def checkpoint(key: str) -> Path:
    return (
        Path(os.environ.get("VISIONIQ_MODEL_CACHE", "var/models"))
        / "hub"
        / "checkpoints"
        / FILES[key]
    )


@lru_cache(maxsize=8)
def valid(path: Path, mtime: int) -> bool:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == SHA256[path.name]


def available(key: str) -> bool:
    if key == "resnet50-flip":
        key = CLS
    if key not in FILES:
        return key in TASKS
    path = checkpoint(key)
    return path.is_file() and valid(path, path.stat().st_mtime_ns)
