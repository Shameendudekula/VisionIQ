# Third-party notices

VisionIQ's own source code is licensed under the Apache License 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Everything listed here keeps its **own** licence or terms and is not covered by VisionIQ's licence. This is an engineering inventory, not legal advice. The provenance review is in [docs/licensing.md](docs/licensing.md#visioniq-source-licence-and-provenance).

## 1. Third-party material contained in this repository

| Material | Where | Source and licence |
|---|---|---|
| ImageNet-1k category names, in torchvision's order | `backend/src/visioniq/modules/model_catalog/labels.py` | torchvision 0.24.0 (`torchvision.models._meta`), BSD 3-Clause, Copyright (c) Soumith Chintala 2016. Full notice: [docs/torchvision.md](docs/torchvision.md) |
| COCO category names (the 80 detection labels plus the background and unused slots) | `backend/src/visioniq/ml/registry.py` | The standard COCO label list as used by torchvision's detection models (torchvision, BSD 3-Clause; see the notice above) |
| Four sample photographs for the public demo | `demo/samples/*.jpg` | WordPress Photo Directory, CC0 1.0 Universal (public domain dedication). Photographers, photo pages and checksums: [demo/samples/SOURCES.md](demo/samples/SOURCES.md). Not covered by VisionIQ's Apache-2.0 licence |

No other third-party source code, fonts, images or datasets are included. Benchmark files in `docs/benchmarks/` and all test fixtures are generated locally.

## 2. Methods implemented from published work (no code incorporated)

| Method | Reference | Used in |
|---|---|---|
| ByteTrack multi-object association | Y. Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box", ECCV 2022. Reference implementation: MIT | `backend/src/visioniq/ml/motion.py` |
| Constant-velocity Kalman filter over (cx, cy, aspect, height) with height-scaled noise (weights 1/20 and 1/160) | N. Wojke, A. Bewley, D. Paulus, "Simple Online and Realtime Tracking with a Deep Association Metric" (DeepSORT), ICIP 2017. Reference implementation: GPL-3.0; **no code from it is used** | `backend/src/visioniq/ml/motion.py` |
| Hungarian (minimum-cost) assignment | H. W. Kuhn, 1955; the primal-dual shortest augmenting path formulation | `backend/src/visioniq/ml/motion.py` |
| Faster R-CNN, ResNet-50 | S. Ren et al., NeurIPS 2015; K. He et al., CVPR 2016 (run through torchvision) | Inference workers |

## 3. Model checkpoints and datasets (not included, downloaded by each user)

| Item | Terms |
|---|---|
| `fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth` (COCO) and `resnet50-11ad3fa6.pth` (ImageNet), from download.pytorch.org | Published by the PyTorch project. torchvision's code is BSD 3-Clause; the [model documentation](https://docs.pytorch.org/vision/stable/models.html) asks users to review the terms of the weights and their training data separately. VisionIQ does not redistribute them and grants no rights to them |
| COCO and ImageNet (training data of those checkpoints) | [COCO terms of use](https://cocodataset.org/#termsofuse); [ImageNet terms of access](https://www.image-net.org/download.php) |
| Public demo (`demo/`) | The demo server downloads the same two checkpoints from download.pytorch.org at runtime, verifies their SHA-256 digests and keeps them in its own cache. They are not committed and are not served to visitors, who receive only predictions. Whoever deploys the demo uses them under the terms above ([docs/public-demo.md](docs/public-demo.md#models-and-provenance)) |
| `generated-regions-v1.data` (optional experimental classifier data) | Built locally from features of the COCO-trained detector; treated under the same terms as the checkpoints and never committed ([guide](docs/experimental-classifier.md)) |

## 4. Software dependencies (installed at build time, not included)

Dependencies are installed from `backend/pyproject.toml`, `backend/requirements-linux-arm64.lock` and `frontend/package-lock.json`; none are vendored into this repository. Full inventories with versions and declared licences:

- Python runtime: [docs/backend-runtime.csv](docs/backend-runtime.csv) (66 entries, including the ML image's PyTorch 2.9.0 and torchvision 0.24.0, both BSD)
- npm production closure: [docs/npm-runtime.csv](docs/npm-runtime.csv) (101 entries, including optional platform variants)
- Public demo (`demo/requirements.txt`): [docs/demo-runtime.csv](docs/demo-runtime.csv) (42 entries, including Streamlit 1.69.0, Apache-2.0)

All entries declare permissive licences (MIT, MIT-0, MIT-CMU, ISC, BSD, Apache-2.0, 0BSD, PSF-2.0, Unlicense or combinations of these) except the following, which carry obligations beyond keeping a notice when they are **distributed** (for example inside a published container image):

| Component | Licence | Use in VisionIQ |
|---|---|---|
| `psycopg`, `psycopg-binary` 3.3.10 | LGPL-3.0-only | PostgreSQL driver, used unmodified as a separately installed library. The binary wheel bundles native client libraries (libpq, OpenSSL and others) |
| `@img/sharp-libvips-*` 1.3.5 and `@img/sharp-wasm32` / `@img/sharp-win32-*` 0.35.6 | LGPL-3.0-or-later (libvips), combined with Apache-2.0 and MIT | Optional image library loaded by Next.js; only the matching platform package is installed |
| `certifi` 2026.11.20 | MPL-2.0 | CA certificate bundle, used unmodified |
| `caniuse-lite` 1.0.30001832 | CC-BY-4.0 | Browser-support data used by the Next.js build tooling |

Pillow 13.0.0 (MIT-CMU) wheels bundle native image libraries whose licence texts Pillow ships in its `LICENSE` file. Inspected on 25 December 2026, the Linux aarch64 wheel in the backend images contains libjpeg-turbo, libpng, libwebp, libtiff, OpenJPEG, libavif, Little CMS 2, FreeType, HarfBuzz, Brotli, zstd, liblzma, libxcb and libXau. `PIL.features` reports libimagequant (GPL-3.0), raqm and FriBiDi as **not present**. VisionIQ decodes uploads only with the JPEG, PNG and WebP plugins.

Container base images (PostgreSQL, Redis, Mailpit, Python, Node.js) are pulled by digest from Docker Hub under their own licences. No VisionIQ container image has been published; publishing one would require shipping the licence texts of everything inside it.
