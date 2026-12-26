"""VisionIQ public demo: a resource-bounded front end for VisionIQ's own inference code.

The demo imports the application's modules from ``backend/src`` instead of reimplementing them:
detection and classification run through :func:`visioniq.ml.analysis.infer`, and uploads are
parsed by :mod:`visioniq.modules.media.containers`. Nothing in the demo uses the database, Redis,
Celery, email or the account system.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_SRC = REPO_ROOT / "backend" / "src"

if str(BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRC))
