# Model use and licensing

The application uses only the checkpoints listed below. No weights, training sets, derived feature files, system libraries, browser binaries or codec packages are included in this repository. Each user downloads the checkpoints from the PyTorch project (see the [deployment guide](deployment.md#obtain-the-model-checkpoints)) and is responsible for complying with their terms. VisionIQ grants no rights to the weights or their training data, and no permission to redistribute them is assumed.

The [public demo](public-demo.md) follows the same rule: its server downloads the two checkpoints below from download.pytorch.org at runtime, verifies them and never serves them to visitors. Its four sample photographs are CC0 1.0 ([sources](../demo/samples/SOURCES.md)).

| Configuration | Training reference | SHA-256 |
|---|---|---|
| [Faster R-CNN ResNet-50 FPN V2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html), fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth | COCO V1 | dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf |
| [ResNet-50](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html), resnet50-11ad3fa6.pth | ImageNet V2 | 11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca |

ResNet-50 with horizontal flip averaging reuses the second checkpoint. The two RGB clustering choices and two contrast methods use no pretrained weights. The historical RF-DETR registry and its download command are inactive for this workflow. Its older comments about approval are historical. No legacy model acquisition is authorized here.

[torchvision source licence](https://github.com/pytorch/vision/blob/main/LICENSE) is BSD 3-Clause. [The model documentation](https://docs.pytorch.org/vision/stable/models.html) calls for separate review of pretrained weight terms and training data. Review [COCO](https://cocodataset.org/#termsofuse) image-specific rights and [ImageNet](https://www.image-net.org/download.php) access conditions before any other use. The synthetic clock, moving clock, metadata and anomaly fixtures are generated locally.

## Models outside the approved scope

The owner confirmed that only Faster R-CNN ResNet-50 FPN V2 and ResNet-50 may be used. The following alternatives are retained for the historical record. Neither is authorized for download or use. Semantic segmentation is outside this recovery scope. Classical RGB k-means remains available.

[DeepLabV3 MobileNetV3 Large](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.segmentation.deeplabv3_mobilenet_v3_large.html) would supply semantic masks for 20 Pascal VOC classes plus background, using COCO subset training. The official weight metadata lists 42.3 MB and 10.45 GFLOPS. This is a lower-compute option for the ARM64 CPU stack with existing torchvision. Expect latency to depend on image size and system load. No local latency, accuracy or native Apple GPU support has been measured. Code licensing and model/data rights must be reviewed separately. No additional checkpoint was downloaded.

The [SSDLite320 MobileNetV3 Large](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html) COCO detector (13.4 MB, 0.58 GFLOPS) would be a candidate for more CPU headroom. It remains excluded from the live pipeline. A model change cannot guarantee sustained performance.

## Distribution review

See [Python runtime metadata](backend-runtime.csv) and [npm production lock entries](npm-runtime.csv). npm lists optional platform variants. These inventories do not establish redistribution permission. The psycopg packages and some libvips packages report LGPL terms. Keep separately installed packages, image layers and notices under their own licences. Review the full transitive dependency and container inventories for the actual distribution method.

## VisionIQ source licence and provenance

VisionIQ's own source code is licensed under the [Apache License 2.0](../LICENSE), copyright 2026 DUDEKULA SHAMEEN. The [NOTICE](../NOTICE) file is the historical project notice, restored unchanged. Third-party components keep their own terms; see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). No PyAV or external codec dependency is included.

The licence was restored on 25 December 2026 after the following provenance review of every file in the publication candidate.

- **Origin of the files.** [`inventory.csv`](inventory.csv) traces 364 files to four sources, all artifacts of the owner's own VisionIQ project:
  - 113 come from the owner's earlier VisionIQ container builds,
  - 107 from the owner's development backup history,
  - 55 from the owner's 17 December 2026 reference archive,
  - 89 were written during the recovery.

  The other 21 files were written after the inventory. They are the experimental classifier modules, tests, scripts and benchmark outputs, which are byte-identical to the owner's recovery workspace, and the release files (LICENSE, NOTICE, CI checksums, documentation and tests). No file comes from a third-party repository, package or snippet collection.
- **AI-assisted development.** VisionIQ was developed with assistance from Claude Code and Codex, under the owner's direction. Anthropic's and OpenAI's terms assign to the user whatever rights they hold in generated output. This does not by itself prove that no output reproduces third-party code, so the following checks were made.
- **Search for embedded third-party code.** There are no third-party copyright headers, licence headers, vendored packages, UI-kit copies or font files in the source. The favicon is an inline SVG written for the project.
- **Highest-risk module.** `backend/src/visioniq/ml/motion.py` implements ByteTrack with a constant-velocity Kalman filter, a design whose best-known reference code (DeepSORT) is GPL-3.0. It was compared with DeepSORT's `kalman_filter.py` and with ByteTrack's `kalman_filter.py`, `byte_tracker.py` and `matching.py` (MIT):
  - The only identical lines are `return mean, covariance` and `import numpy as np`.
  - The longest shared run is 14 tokens, which is the published noise-parameter expression.
  - The update step uses a different solver, and the assignment solver is VisionIQ's own.

  The module is an independent implementation of the published method. The method and its parameters are credited in THIRD_PARTY_NOTICES.md.
- **Third-party data in the source.** The ImageNet category list comes from torchvision, and its BSD 3-Clause notice is reproduced in [torchvision.md](torchvision.md). The COCO category names are the standard label list used by torchvision's detection models. Benchmark files in `docs/benchmarks/` were generated locally from procedurally drawn images.

Residual risk: no automated scan can prove that a work contains no unattributed third-party expression. The review found no evidence of any. Material that is generated without human authorship may also have limited copyright protection; this affects how far the licence can be enforced, not whether the code can be published.

This document is an engineering record, not legal advice.

The optional experimental classifier data file (`generated-regions-v1.data`) contains features computed by the COCO-trained detector. It is therefore treated like the weights: it is not committed, and users build it locally ([guide](experimental-classifier.md)). The ImageNet category list in `backend/src/visioniq/modules/model_catalog/labels.py` comes from torchvision; its BSD 3-Clause notice is reproduced in [torchvision.md](torchvision.md).
