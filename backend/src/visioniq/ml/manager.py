"""Per-worker-process model lifecycle (docs/model-registry.md, "Registry and lifecycle").

- **Lazy:** a model is loaded on first use, never at import or process start.
- **Once:** concurrent first uses load it once (a lock per process).
- **Bounded:** at most ``max_loaded`` models stay loaded; the least recently used is unloaded
  first, so a worker's memory is bounded by its largest models, not by the catalogue.
- ``unload_all`` runs on worker shutdown.
"""

import threading
from collections import OrderedDict
from collections.abc import Callable

from visioniq.ml.base import DetectionModel
from visioniq.ml.devices import Device
from visioniq.ml.errors import UnknownModelError
from visioniq.ml.types import ModelSpec

AdapterFactory = Callable[[ModelSpec], DetectionModel]


class ModelManager:
    def __init__(
        self,
        specs: dict[str, ModelSpec],
        factory: AdapterFactory,
        *,
        max_loaded: int = 1,
    ) -> None:
        if max_loaded < 1:
            raise ValueError("max_loaded must be at least 1")
        self._specs = specs
        self._factory = factory
        self._max_loaded = max_loaded
        self._loaded: OrderedDict[tuple[str, Device], DetectionModel] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def specs(self) -> dict[str, ModelSpec]:
        return self._specs.copy()

    def get(self, key: str, device: Device) -> DetectionModel:
        spec = self._specs.get(key)
        if spec is None:
            raise UnknownModelError(key)
        with self._lock:
            slot = (key, device)
            model = self._loaded.get(slot)
            if model is not None:
                self._loaded.move_to_end(slot)
                return model
            while len(self._loaded) >= self._max_loaded:
                _, evicted = self._loaded.popitem(last=False)
                evicted.unload()
            model = self._factory(spec)
            model.load(device)
            self._loaded[slot] = model
            return model

    @property
    def loaded_keys(self) -> list[tuple[str, Device]]:
        with self._lock:
            return list(self._loaded)

    def unload_all(self) -> None:
        with self._lock:
            while self._loaded:
                _, model = self._loaded.popitem()
                model.unload()
