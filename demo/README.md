# VisionIQ Public Demo

> VisionIQ Public Demo — resource-optimized demonstration of the complete VisionIQ computer vision platform.

A single Streamlit page that runs VisionIQ's own detection (Faster R-CNN ResNet-50 FPN v2) and classification (ResNet-50) code on one image at a time. It has no database, workers or accounts, and it stores nothing between visits.

- Entry point: `demo/streamlit_app.py` (run from the repository root so `.streamlit/config.toml` applies)
- Dependencies: `demo/requirements.txt` (Linux x86-64 or arm64, Python 3.12)
- Sample images: `demo/samples/` (CC0; see [SOURCES.md](samples/SOURCES.md); not covered by the Apache-2.0 licence)
- Tests: `demo/tests/` (`python -m pytest -q` from this folder)

The model checkpoints are not in the repository. The server downloads them from download.pytorch.org on first use and verifies their SHA-256 digests before loading them.

Architecture, limits, security, measured performance, local start, deployment and rollback are covered in [docs/public-demo.md](../docs/public-demo.md).
