import os
import sys
from pathlib import Path

import pytest

DEMO_DIR = Path(__file__).resolve().parents[1]
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from visioniq_demo import models  # noqa: E402

SAMPLES = DEMO_DIR / "samples"


def _weights_present() -> bool:
    if not os.environ.get(models.MODEL_DIR_ENV):
        return False
    return all(
        (models.checkpoint_dir() / info.source.filename).is_file()
        for info in models.MODELS.values()
    )


requires_weights = pytest.mark.skipif(
    not _weights_present(),
    reason=f"set {models.MODEL_DIR_ENV} to a directory with hub/checkpoints holding both "
    "verified checkpoints",
)


@pytest.fixture
def sample_bytes() -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(SAMPLES.glob("*.jpg"))}
