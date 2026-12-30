# VisionIQ

A self-hosted computer vision workspace. You can upload images and short videos, run object detection, classification, colour segmentation and anomaly scoring as background jobs, and run live detection from a browser camera. It has accounts, private per-user storage and a durable email workflow.

VisionIQ is a portfolio and engineering project for local evaluation. It is not a production service, and none of its models has been validated for accuracy on real-world data (see [Limitations](#limitations)).

## Problem

Most computer vision demos are a single script around a model. VisionIQ explores the system around the model:

- authenticated multi-user access,
- validated and privately stored media,
- jobs that survive worker crashes and can be cancelled or retried,
- a live camera path with bounded latency,
- honest reporting of what each model can and cannot do.

## Features

| Area | What it does |
|---|---|
| Image Lab | Upload JPEG, PNG or WebP images. Run Faster R-CNN object detection (80 COCO classes), ResNet-50 ImageNet classification (plain or horizontal-flip averaged), RGB k-means colour segmentation, or contrast-based anomaly scoring. Results include JSON and CSV export and annotated images |
| Anomaly profiles | Fit a decision threshold from 5–32 normal reference images. Versioned refits and manual thresholds, heatmaps, and evaluation against labels you supply ([details](docs/profiles.md)) |
| Video Lab | Sample up to 60 frames of a clip (at most 60 seconds) in the browser. Detection with a NumPy Kalman-filter tracker, a timeline, line-crossing counts, and GIF/WebM exports. Optional private MP4/MOV archive with metadata boxes neutralized |
| Live detection | Browser camera frames over HTTP, or over an authenticated WebSocket with per-session object tracking. Also a personal "match my items" mode using ResNet-50 embeddings, and an [experimental 84-category classifier](docs/experimental-classifier.md) |
| Jobs | Durable queue with claim tokens, heartbeats, deadlines, cooperative cancellation, retry lineage and a maintenance reaper for lost workers |
| Model and Performance Labs | Checkpoint availability verified by SHA-256, worker runtime reports, per-run latency measurements and benchmark exports |
| Accounts | Email-first registration: the inbox owner chooses the password. Also password reset, session management, CSRF protection, rate-limited login, account deletion, and a transactional email outbox with a supervised SMTP sender |

Usage details for each section are in the [user guide](docs/user-guide.md).

## Architecture

```
Browser (Next.js 15, React 19, TypeScript)
   │  HTTP /api/v1  ·  WebSocket /api/v1/live/ws
   ▼
FastAPI API ──► PostgreSQL 18 (authoritative state, results, email outbox)
   │       └──► Redis 8 (Celery broker, rate limits, short-lived live frames)
   ▼
worker (job relay) ──► model-worker   (Celery: default + long queues)
                       live-worker    (Celery: live HTTP frames)
                       channel-worker (WebSocket tracking sessions)
notifier (outbox → SMTP)   maintenance (reaper, media reconciliation)
```

Docker Compose runs eleven long-running services: postgres, redis, api, worker, model-worker, live-worker, channel-worker, notifier, maintenance, frontend and Mailpit (development only). It also runs a one-shot `migrate` service. See [ARCHITECTURE.md](ARCHITECTURE.md) for request paths, state transitions and inference settings.

## Technology

- **Backend:** Python 3.12, FastAPI, SQLAlchemy 2 (async), Alembic, Pydantic settings, Celery, argon2-cffi, Pillow, NumPy
- **ML:** PyTorch 2.9 and torchvision 0.24 (CPU), Faster R-CNN ResNet-50 FPN v2 (COCO), ResNet-50 (ImageNet). Inference runs in Linux containers only
- **Frontend:** Next.js 15, React 19, TypeScript, TanStack Query, Tailwind CSS, Recharts, Playwright (Node.js 24 LTS)
- **Infrastructure:** Docker Compose, PostgreSQL 18, Redis 8, Mailpit for local mail
- **Quality:** pytest, Ruff, mypy (strict), ESLint, `tsc`, Gitleaks, pre-commit

## Existing Docker volumes

Before rebuilding a stack that previously ran as root, stop writers and take a verified backup. The backend now uses UID/GID 10001. Existing root-owned private files with modes 0600 and 0700 will be inaccessible. Keep the original media and models volumes intact. Prepare offline copies in **new** volumes, map the copies to 10001:10001, verify file hashes and switch only those two mounts via a Compose override. Leave PostgreSQL and Redis unchanged. Keep using the override on subsequent starts. Never run the application as root to bypass this check. For SMTP deployments, check that UID 10001 can read the mounted password file without making it public. Fresh Docker-managed volumes inherit ownership from the image.

For the local `visioniq_release` project, run the following only after verifying the backup and stopping writers. Use the same Docker context as the running release. The API image must have been built from this checkout.

```sh
docker compose -p visioniq_release -f docker-compose.yml -f docker-compose.dev.yml stop
sh scripts/prepare_private_volumes.sh viq-qa-hardened-api
docker compose -p visioniq_release -f docker-compose.yml -f docker-compose.dev.yml -f docker-compose.nonroot.yml config --volumes
```

The helper checks the original project labels and refuses mounted sources or existing destinations. It uses a network-isolated root process solely to copy and verify files, never to run the application. It creates `visioniq_release_media_uid10001` and `visioniq_release_models_uid10001`. Stop on any failure. A partial target must be set aside for review. Only after both copies pass, use the same three files with `up -d --build` for cutover. The override keeps the original PostgreSQL and Redis names. Keep writers offline until validation is complete. If copying fails before cutover, use the prior Compose configuration with `start` to resume the old containers.

Run `sh scripts/check_container_permissions.sh API_IMAGE ML_IMAGE FRONTEND_IMAGE` on built images to check the unmounted defaults offline. Verify mounted storage separately.

## Installation

Requirements: Docker Desktop (or Docker Engine) with Compose v2, Python 3, `curl` and `shasum`. The only verified platform is Apple Silicon running Linux ARM64 containers. On x86-64 the Python dependencies are not pinned by the lockfile.

```sh
git clone https://github.com/Shameendudekula/VisionIQ.git
cd VisionIQ
python3 scripts/setup.py          # writes .env with random secrets (git-ignored)
```

**Model checkpoints.** The two pretrained checkpoints are not in this repository. Download them from the PyTorch project and verify their SHA-256 values. Review [model and data terms](docs/licensing.md) first.

```sh
export WEIGHTS_DIR="$HOME/visioniq-weights"
mkdir -p "$WEIGHTS_DIR"
curl -fL -o "$WEIGHTS_DIR/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth" \
  https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth
curl -fL -o "$WEIGHTS_DIR/resnet50-11ad3fa6.pth" \
  https://download.pytorch.org/models/resnet50-11ad3fa6.pth
(cd "$WEIGHTS_DIR" && shasum -a 256 -c - <<'SUMS'
dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf  fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth
11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca  resnet50-11ad3fa6.pth
SUMS
)
```

**Build, import and start.**

```sh
DC="docker compose -f docker-compose.yml -f docker-compose.dev.yml"
$DC build
$DC run --rm --no-deps -T -v "$WEIGHTS_DIR:/input:ro" model-worker python - < scripts/import_models.py
$DC up -d --no-build --wait --wait-timeout 240
$DC exec -T api alembic check
```

The importer re-verifies both SHA-256 values and never overwrites existing weights. When everything is up:

| | URL |
|---|---|
| Application | http://localhost:13759 |
| Local mailbox (Mailpit) | http://localhost:18059 |
| API readiness | http://localhost:18759/api/v1/health/ready |

Register with any address. Open the verification email in Mailpit, then choose a display name and a password of at least 15 characters. To use other ports, set `WEB_PORT`, `API_PORT` and `MAIL_PORT` before building. The API origin is compiled into the frontend.

The [deployment guide](docs/deployment.md) covers more: alternative project names and ports, diagnostics, real SMTP delivery behind HTTPS, and the optional dedicated-Gmail sender. To add the optional Trained objects mode, follow the [experimental classifier guide](docs/experimental-classifier.md).

## Testing

Backend tests need Python 3.12, a PostgreSQL database whose name ends in `_test` (the role must be allowed to create databases), and Redis database 15. The suite refuses any other database name or Redis database 0. Three submission tests also need the two verified checkpoints, laid out as `<cache>/hub/checkpoints/*.pth`. PyTorch is not required.

```sh
cd backend
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
export VISIONIQ_TEST_DATABASE_URL=postgresql+psycopg://visioniq@127.0.0.1:5432/visioniq_test
export VISIONIQ_TEST_REDIS_URL=redis://127.0.0.1:6379/15
export VISIONIQ_MODEL_CACHE=/path/to/cache   # contains hub/checkpoints/<both .pth files>
ruff check src migrations tests && ruff format --check src migrations tests && mypy src
python -m pytest -q

cd ../frontend                              # Node.js 24 LTS, as in CI
npm ci && npm run typecheck && npm run lint && npm run build
```

The Playwright end-to-end suite runs against a running development stack. It creates synthetic accounts and reads Mailpit, so point it only at a disposable stack. See [docs/testing.md](docs/testing.md).

**Results of the release check (25 December 2026).** Run on a clean copy of exactly the files in this repository, on Apple Silicon:

| Check | Result |
|---|---|
| Ruff lint and format, mypy `--strict` | Clean: 257 files formatted, 151 source files type-checked |
| Backend pytest (Python 3.12.14, PostgreSQL 18, Redis 8, both checkpoints in the model cache) | **1,822 passed, 4 skipped, 0 failed.** One skip is the opt-in RF-DETR integration test, which needs ML dependencies outside this scope. Three apply only when a local `.env`, `backend/.env` or `frontend/.env.local` exists |
| Frontend: `npm ci`, `tsc`, ESLint, strict E2E type check, `next build` (Node.js 24) | All passed. 19 static pages and 1 dynamic route |
| Playwright end-to-end (Chromium, 0 retries) against the Docker stack with both checkpoints and the experimental classifier data installed | **33 passed** |
| Gitleaks (directory and Git-history modes) | No findings after 8 reviewed false positives were listed by exact fingerprint in `.gitleaksignore` |

Not covered by automated tests:

- a physical webcam,
- delivery to real email inboxes,
- platforms other than Apple Silicon with Linux ARM64 containers,
- the GitHub Actions workflow, which had not run yet when this release was prepared.

## Benchmark results

All figures below were recorded on one Apple Silicon host running Linux ARM64 containers on CPU, with two PyTorch threads per worker. They are engineering measurements, not accuracy claims.

**Latency.** The first two rows were measured on synthetic inputs between 19 and 21 December 2026. The last row comes from this release's end-to-end run.

| Measurement | Result |
|---|---|
| ResNet-50 single-image benchmark (1 warm-up, 20 timed iterations, one generated image) | 52.2 ms mean, 51.0 ms median, 56.3 ms P95 (≈18.9 images/s) |
| Live HTTP detection, Chromium with generated video, 60 frames after 2 warm-ups (4 runs) | 2.6–3.9 processed FPS; capture-to-display median 239–273 ms, P95 375–512 ms |
| Same measurement during the 25 December 2026 release check (1 run each) | Standard: 3.2 FPS, median 301 ms, P95 373 ms. Trained objects: 2.5 FPS, median 299 ms, P95 394 ms |

These runs do not show a sustained 5 FPS, and a physical webcam has not been measured. Timing definitions are in [docs/testing.md](docs/testing.md#timing-definitions).

**Synthetic detection evaluation (experimental classifier).** The test set is 672 procedurally drawn objects in 168 generated scenes. Training and test scenes share the same drawing templates.

| Detector | Precision | Recall |
|---|---:|---:|
| Faster R-CNN, unmodified (0.75 cutoff) | 63.1% | 16.8% |
| Faster R-CNN regions + ridge classifier ("Trained objects") | 97.9% | 78.0% |

These are the figures of the reference build. Rebuilding with this repository's pinned Pillow 13.0.0 gives a slightly different data file, with 97.9% precision and 78.3% recall. This result says how well the classifier separates *drawings made from its own templates*. It says nothing about accuracy on photographs or real camera images, which has not been measured for any model in VisionIQ. Full method and caveats: [docs/experimental-classifier.md](docs/experimental-classifier.md).

## Limitations

- **No real-world accuracy validation.** Detection and classification use pretrained COCO and ImageNet checkpoints without fine-tuning or evaluation on your data. The anomaly methods are colour and edge contrast baselines with no industrial defect validation.
- **CPU-only, single host.** Long jobs (video, profile fits, benchmarks) share one model worker with image jobs and can delay them. The live detector uses a reduced input size (192-pixel short edge, 16 proposals) and can miss small or crowded objects.
- **Live camera acceptance on a physical webcam is outstanding.** Automated tests use Chromium's generated camera.
- **Local evaluation configuration.** The default stack uses HTTP on loopback, unauthenticated internal Redis and a development mailbox. It is not a hardened deployment.
- **Recovered codebase.** The project was rebuilt from partial snapshots after the original repository was lost. Git history starts at this release. See [RECOVERY.md](RECOVERY.md) and the [engineering report](COMPLETION.md).
- Only Apple Silicon with Linux ARM64 containers has been verified.

## Security

- Passwords are hashed with Argon2. Sessions use HttpOnly SameSite cookies, a separate CSRF token checked on every unsafe request, origin checks, idle and absolute expiry, and revocation.
- Registration and reset tokens are single-use, purpose-bound and stored hashed. Responses do not reveal whether an address exists.
- Every media, job and profile query is scoped to the caller's workspace, and foreign IDs return 404. Uploads are size-limited and decoded to validate them. Stored images keep only the colour profile and orientation; GPS, camera and other metadata are removed.
- Secrets come from a git-ignored `.env` generated locally, or from secret files. SMTP credentials are never accepted on command lines.
- `.gitignore` excludes environment files, keys, archives, model weights and runtime data. A pre-commit hook also refuses force-added environment files, keys and archives, and files over 1 MB. A Gitleaks scan of this release found no credentials in tracked files.

Read [SECURITY.md](SECURITY.md) for privacy boundaries and the checklist before any shared deployment. Report vulnerabilities privately to the repository owner rather than in a public issue.

## Project documents

[Architecture](ARCHITECTURE.md) · [Security](SECURITY.md) · [User guide](docs/user-guide.md) · [Deployment](docs/deployment.md) · [Cloud deployment](docs/cloud-deployment.md) · [Testing](docs/testing.md) · [Migrations](docs/migrations.md) · [Anomaly profiles](docs/profiles.md) · [Experimental classifier](docs/experimental-classifier.md) · [Licensing](docs/licensing.md) · [Recovery record](RECOVERY.md) · [Engineering report](COMPLETION.md)

## Licence

VisionIQ's source code is licensed under the [Apache License 2.0](LICENSE). Copyright 2026 DUDEKULA SHAMEEN; see [NOTICE](NOTICE). VisionIQ was developed with assistance from Claude Code and Codex.

The PyTorch checkpoints, their training datasets, the generated classifier data and all dependencies keep their own terms: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [docs/licensing.md](docs/licensing.md).
