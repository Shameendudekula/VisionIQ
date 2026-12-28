from visioniq.ml.catalogue import CLS, DET, FILES, SHA256, TASKS, TORCHVISION_VERSION, checkpoint
from visioniq.ml.registry import COCO_CLASS_NAMES
from visioniq.modules.model_catalog.labels import IMAGENET


class ModelSpec:
    def __init__(self, key: str, task: str) -> None:
        self.key = key
        self.task = task
        canonical = CLS if key == "resnet50-flip" else key
        self.digest = SHA256.get(FILES.get(canonical, ""))
        self.display_name = {
            DET: "Faster R-CNN ResNet-50 FPN V2",
            CLS: "ResNet-50",
            "resnet50-flip": "ResNet-50 with horizontal flip averaging",
        }.get(key, key)
        self.class_names: tuple[str, ...] = (
            COCO_CLASS_NAMES
            if task == "detection"
            else IMAGENET
            if task == "classification"
            else ()
        )
        self.framework = "torchvision" if self.digest else "classical"
        self.framework_version = TORCHVISION_VERSION if self.digest else "v1"
        self.variant = "COCO V1" if key == DET else "ImageNet V2" if self.digest else "v1"
        self.license = "BSD-3-Clause (torchvision code)" if self.digest else "Project code"
        self.approved_use = "local evaluation"
        self.input_size = 800 if key == DET else 224 if self.digest else 0
        self.segmentation_kind = "RGB clustering" if task == "segmentation" else None
        self.limitation = {
            "segmentation": "Clusters colours without semantic labels.",
            "anomaly": "Contrast scores are sensitive to lighting.",
            "detection": "Live mode uses smaller inputs and fewer proposals.",
        }.get(task, "Closed set of ImageNet categories.")

    @property
    def size(self) -> int | None:
        if not self.digest:
            return None
        try:
            return checkpoint(CLS if self.key == "resnet50-flip" else self.key).stat().st_size
        except OSError:
            return None


REGISTRY = {key: ModelSpec(key, task) for key, task in TASKS.items()}
