# VisionIQ Public Demo

> VisionIQ Public Demo — resource-optimized demonstration of the complete VisionIQ computer vision platform.

The public demo is a single Streamlit page in [`demo/`](../demo/) that runs VisionIQ's own detection and classification code on one image at a time. It is built to run on a free Streamlit Community Cloud app. It is a showcase, not a hosted copy of the platform: the full application (accounts, live streams, workers, database) is self-hosted with Docker Compose as described in the [README](../README.md#installation).

**Status:** not deployed yet. The live link is added to the README only after a deployment has been checked in a browser.

## Full application and demo

| | Full application | Public demo |
|---|---|---|
| Interface | Next.js frontend, FastAPI API | One Streamlit page |
| Services | PostgreSQL, Redis, Celery workers, model worker, live worker, Mailpit | One Python process; no database, queue broker, email or background workers |
| Inputs | Images, video, live camera streams, saved channels | One still image: a bundled sample, an upload, or a camera snapshot |
| Models | Faster R-CNN ResNet-50 FPN v2 and ResNet-50, plus classical methods and the experimental region classifier | The same two checkpoints, through the same `visioniq.ml.analysis` code |
| Users | Accounts, verification email, history | Anonymous; nothing is stored between visits |
| Hosting | Your own machine or server (about 3 GB of RAM for the stack) | Streamlit Community Cloud free tier |

## How it works

```
browser ──upload/sample/snapshot──▶ Streamlit session (in memory)
                                      │
                                      ├─ images.load_image   size, format and pixel checks; the backend's
                                      │                      strict JPEG/PNG/WebP cleaners; Pillow decode
                                      │
                                      ├─ models.InferenceGate  one model operation at a time, FIFO queue of 5,
                                      │                        90-second wait limit
                                      │
                                      ├─ visioniq.ml.analysis.infer   (backend/src, unchanged)
                                      │      └─ checkpoints verified by SHA-256, loaded with weights_only=True
                                      │
                                      └─ render.annotate → PNG kept in session memory for download
```

- [`demo/streamlit_app.py`](../demo/streamlit_app.py): page layout, session state, result views.
- [`demo/visioniq_demo/images.py`](../demo/visioniq_demo/images.py): upload validation and decoding. It reuses `visioniq.modules.media.containers`, the same strict container cleaners the full application uses.
- [`demo/visioniq_demo/models.py`](../demo/visioniq_demo/models.py): checkpoint download and verification, the inference gate, and thin wrappers around `visioniq.ml.analysis`.
- [`demo/visioniq_demo/render.py`](../demo/visioniq_demo/render.py): box drawing in the frontend's colours, PNG export without metadata.
- [`.streamlit/config.toml`](../.streamlit/config.toml): upload limit, XSRF protection, hidden error details, no usage statistics, theme.

No file under `backend/` or `frontend/` is changed by the demo.

## Features

**Included**

- Object detection with boxes, labels, confidence scores and per-label counts, using Faster R-CNN ResNet-50 FPN v2 (COCO, 80 categories).
- Two detector settings, both from the full application:
  - **Fast**: the live-camera configuration (192-pixel short side, 16 region proposals). Typically under one second; finds large, clear objects.
  - **Detailed**: the standard configuration (800-pixel short side, 1,000 proposals). Finds small and overlapping objects; several seconds per image on a shared CPU.
- Confidence threshold slider. It filters the stored result instantly, with no second inference (see the note in the code about why that is equivalent).
- Image classification, top 5 ImageNet classes, with ResNet-50.
- Four bundled CC0 sample photos ([sources](../demo/samples/SOURCES.md)), upload (JPEG, PNG or WebP, up to 8 MiB), and an optional camera snapshot.
- Original and annotated images side by side, a count chart and a detection table.
- Measured timings for each run: decode, model inference and end to end, on the server that ran it.
- Download of the annotated image as PNG.
- Reset, loading states (including a cold-start message while a model loads), and clear error messages.

**Not included, and why**

| Feature in the full application | Reason it is left out |
|---|---|
| Live camera streams and multi-object tracking | Needs continuous frames and a dedicated live worker; a shared free CPU cannot sustain it for public visitors |
| Video upload and analysis | Long jobs need background workers and temporary storage |
| Accounts, history, saved channels, email | Need PostgreSQL, Redis and a mail service; the demo stores nothing |
| Model lab, trained objects, experimental region classifier | Need a writable model store and locally built data files |
| Segmentation and anomaly methods | Kept to the two checkpoints the owner has approved, to stay inside the memory limit |

## Models and provenance

| Model | Checkpoint | SHA-256 | Size |
|---|---|---|---|
| Faster R-CNN ResNet-50 FPN v2 (COCO) | `fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth` | `dd69338a…a58706bf` | 175,221,657 bytes |
| ResNet-50 (ImageNet-1k) | `resnet50-11ad3fa6.pth` | `11ad3fa6…eab379ca` | 102,540,417 bytes |

- The checkpoints are **not** in the repository and are not served to visitors. On first use the server downloads them over HTTPS from `download.pytorch.org`, the official PyTorch location. Before saving, it checks the exact size and the SHA-256 digest pinned in `visioniq.ml.catalogue` and [`.github/checkpoints.sha256`](../.github/checkpoints.sha256).
- Files are written with mode 0600 in a 0700 directory (`~/.cache/visioniq-demo`, or `VISIONIQ_DEMO_MODEL_DIR`). A corrupt cached file is refused, never silently replaced.
- Loading goes through `visioniq.ml.analysis.load`, which checks the digest again and uses `torch.load(weights_only=True)`.
- Terms: see [licensing](licensing.md) and [third-party notices](../THIRD_PARTY_NOTICES.md#3-model-checkpoints-and-datasets-not-included-downloaded-by-each-user). VisionIQ grants no rights to the weights or their training data. Whoever deploys the demo runs the checkpoints under the PyTorch, COCO and ImageNet terms, as with the full application.

## Limits

| Limit | Value | Where |
|---|---|---|
| Upload size | 8 MiB (also the Streamlit server limit) | `images.MAX_UPLOAD_MB`, `.streamlit/config.toml` |
| Formats | JPEG, PNG, WebP; detected from the file's bytes, not its name; single frame only | `images.detect_format`, backend cleaners |
| Pixels | 16 million, checked from the header before decoding | `images.MAX_PIXELS` |
| Working size | Longest side reduced to 1,600 pixels | `images.MAX_EDGE` |
| Concurrency | One model operation at a time per process; up to 5 visitors queue in arrival order; a queued request gives up after 90 s and the visitor is asked to retry | `models.InferenceGate` |
| CPU threads | 2 (override with `VISIONIQ_DEMO_TORCH_THREADS`, clamped to 1–4) | `models.configure_torch` |

## Security and privacy

- **Uploads:**
  - Size is checked before parsing.
  - The format comes from magic bytes.
  - The backend's strict container cleaners rebuild the file and drop metadata, animation chunks and unknown segments.
  - The pixel count is checked from the header (decompression-bomb protection), then Pillow decodes with only the detected plugin.
  - Any decoder error becomes a generic message.
  - Error messages never repeat file content; logs record only a short reason code.
- **No remote fetching on behalf of visitors:** the only outbound requests the app makes are the two checkpoint downloads from fixed, pinned URLs.
- **No secrets:** the demo needs no keys, database, email account or environment variables. `.streamlit/secrets.toml` is ignored by Git.
- **Isolation:**
  - Each visitor's image, results and annotated PNG live in that browser session's memory only.
  - The app writes nothing to disk except the verified checkpoints.
  - Another session cannot see them (tested).
- **Errors:** `client.showErrorDetails = "none"` hides tracebacks from visitors; the toolbar is in viewer mode; XSRF protection is on; Streamlit usage statistics are off.
- **Dependency advisories:** audited with pip-audit against OSV on 25 December 2026.
  - The only findings in `demo/requirements.txt` are the Pillow 13.0.0 and PyTorch 2.9.0 advisories already reviewed in [SECURITY.md](../SECURITY.md#known-dependency-advisories-audited-25-december-2026).
  - The same reasoning applies here: the demo never uses `ImageMath`, and torch loads only the two official checkpoints after their SHA-256 digests match. A visitor cannot supply a checkpoint.
  - Streamlit and the other packages had no known advisories.
- **Server-side processing:** images are sent to the server that runs the demo, and the page says so. On Streamlit Community Cloud that is Snowflake's infrastructure. VisionIQ makes no claim about what the hosting provider logs or retains; see Streamlit's own terms and privacy notice.

## Measured performance (local, not hosted)

Measured on 25 December 2026 in a `python:3.12-slim-bullseye` Linux arm64 container limited to 2 CPUs and 2.7 GB, the upper end of the Community Cloud limits. The host was heavily loaded, so treat the numbers as indicative. A hosted app can receive less CPU and memory than this.

| Measurement | Result |
|---|---|
| Installed dependencies | 1.1 GB |
| Checkpoint download | 277.8 MB in total (once per container start) |
| Process memory at start / after imports | 13 MB / 217 MB |
| Detector load / classifier load | 2.0 s / 0.6 s |
| Peak memory (detector in both modes, classifier, repeated runs) | about 1.5–1.6 GB |
| Fast detection, warm (four samples) | 364–594 ms model time |
| Detailed detection, warm (four samples) | 6.6–10.2 s model time |
| Classification, warm | about 250 ms |
| First visit after a cold start | the checkpoint download, plus about 3 s of model loading, before the first result |

**Linux x86-64:**
- The pinned x86-64 set resolves and installs, with the torch and torchvision digests checked.
- Under qemu emulation on an Apple-silicon host, numpy, Pillow, torch, torchvision and Streamlit import, but pandas and pyarrow crash.
- The cause was not determined, and the full demo has not been run on a native x86-64 machine. The first Community Cloud deployment is the x86-64 runtime check: watch its install log and run the checks in step 5 below.

## Run it locally

The pinned requirements are for Linux (x86-64 or arm64, Python 3.12), matching Community Cloud.

**On Linux:**

```bash
python3.12 -m venv .venv-demo
. .venv-demo/bin/activate
pip install -r demo/requirements.txt
streamlit run demo/streamlit_app.py        # run from the repository root
```

**On macOS or Windows, with Docker:**

```bash
docker run --rm -p 127.0.0.1:8501:8501 \
  -v "$PWD":/repo:ro -w /repo \
  -v visioniq-demo-models:/models -e VISIONIQ_DEMO_MODEL_DIR=/models \
  python:3.12-slim-bullseye \
  sh -c "pip install -r demo/requirements.txt && streamlit run demo/streamlit_app.py --server.address 0.0.0.0 --server.headless true"
```

Then open http://localhost:8501. The `visioniq-demo-models` volume keeps the downloaded checkpoints between runs.

**Tests** (from `demo/`, in the same environment plus `pytest`):

```bash
python -m pytest -q                                   # unit and UI tests; real-model tests are skipped
VISIONIQ_DEMO_MODEL_DIR=/path/to/models python -m pytest -q   # with verified checkpoints in hub/checkpoints
```

## Deploy on Streamlit Community Cloud

Streamlit Community Cloud is free. It hosts public apps from a GitHub repository, and an app sleeps after 12 hours without traffic; the next visitor can wake it. Resource limits are set by Streamlit and can change.

1. Sign in at https://share.streamlit.io with the GitHub account that owns the repository, and allow Streamlit to access it.
2. Select **Create app** and choose to deploy from an existing GitHub repository:
   - Repository: `Shameendudekula/VisionIQ`
   - Branch: `main`
   - Main file path: `demo/streamlit_app.py`
   - App URL: choose a subdomain, for example `visioniq-demo`.
3. Open **Advanced settings** and select **Python 3.12**. Leave **Secrets** empty: the demo needs none.
4. Select **Deploy**. Streamlit installs `demo/requirements.txt` (a few minutes) and starts the app. The first detection downloads the detector checkpoint.
5. Check the deployed app before linking to it:
   - the notice and links appear;
   - a Fast detection on a sample finishes;
   - the annotated PNG downloads;
   - an unsupported file is refused;
   - reset clears the page.

Do not add a payment method, upgrade or keep-alive pinging: none is needed.

## Maintenance

- **Dependencies:** `demo/requirements.txt` pins every package. To update, rebuild the environment on Linux, run the demo tests with real weights and the browser checks, and keep torch and torchvision on the CPU wheels with SHA-256 fragments.
- **Models:** the checkpoints and their digests come from `visioniq.ml.catalogue`; changing them is a change to the full application and needs the owner's approval ([licensing](licensing.md)).
- **Sleeping and restarts:** after a restart the server downloads the checkpoints again. Nothing else needs to persist.
- **Logs:** the app's logs are visible to the owner in the Community Cloud workspace. They contain reason codes for rejected uploads, never image content.

## Rollback

- **Take the demo offline:** in the Community Cloud workspace, open the app's menu and choose **Delete** (or **Reboot** to restart it). The repository and full application are unaffected.
- **Undo the code:** the demo lives in `demo/`, `.streamlit/` and its documentation, so `git revert <commit>` removes it without touching the backend or frontend. Remove the README link at the same time if one was added.
