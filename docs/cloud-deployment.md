# Cloud deployment (student credit, scale to zero)

This guide deploys the full VisionIQ application, not the [Streamlit demo](public-demo.md), on low-cost managed services that scale to zero when nobody is using it. It is a **student-credit-supported deployment**, not free hosting: Azure charges are paid from the Azure for Students credit, and nothing here is guaranteed to stay free.

For existing local data, read [Existing Docker volumes](../README.md#existing-docker-volumes) before rebuilding. Every cloud behaviour described below is off by default and is enabled only by the settings in `deploy/azure/main.bicep` and the Vercel build variables.

> **Status:** the hosted stack exists with inference paused. The non-root images and updated template have only been tested locally. The decisions still open are listed in [Before you deploy](#before-you-deploy).

## Architecture

```mermaid
flowchart LR
  B[Browser] -- "pages and /api/v1/* (HTTPS)" --> V[Vercel Hobby<br/>Next.js + edge rewrite]
  V -- "/api/v1/* + x-visioniq-edge secret" --> A
  B -- "camera: wss:// + single-use ticket" --> A
  B -- "uploads up to 64 MB: POST /api/v1/direct/media/* + single-use ticket" --> A
  subgraph ACA[Azure Container Apps, Austria East, Consumption]
    A[visioniq-api 0..1<br/>API + outbox relay + notifier]
    M[visioniq-ml 0..1<br/>consolidated ML runtime]
    J[jobs: sweep every 3 h,<br/>migrate, models]
  end
  A -- "pooled" --> P[(Neon PostgreSQL)]
  A -. "direct: LISTEN, migrations" .-> P
  A <--> R[(Upstash Redis, TLS)]
  M <--> P
  M <--> R
  R -- "KEDA redis list scaler" --> M
  A & M --- F[(Azure Files: media, models)]
  A -- "SMTP 465 TLS" --> G[Dedicated VisionIQ Gmail]
```

| Piece | Service | Scales to zero | Notes |
|---|---|---|---|
| Web app | Vercel Hobby | yes (static + functions) | `frontend/vercel.json` proxies `/api/v1/*` and adds the edge secret. |
| API, relay, notifier | Container App `visioniq-api`, 1 vCPU / 2 GiB in total | yes, HTTP rule, 180 s cool-down | Three containers in one replica. |
| Inference | Container App `visioniq-ml`, 1.5 vCPU / 3 GiB | yes, Redis list rule, 60 s cool-down | `python -m visioniq.worker.combined`: jobs, frame, channel and maintenance processes. |
| Periodic work | Container Apps jobs | runs only on schedule | Outbox sweep, notifier retries, reaper and media clean-up. |
| Database | Neon Free | yes (5 min, fixed on Free) | 100 CU-hours per project per month. Pooled URL for queries; direct URL for `LISTEN` and migrations. |
| Queue, cache, wake signal | Upstash Redis Free | n/a | 500K commands per month; see [Redis budget](#redis-budget). |
| Media and checkpoints | Azure Files Standard LRS | n/a | Private shares; weights are never in an image. |
| Images | GHCR | n/a | No container registry charge. |
| Email | Dedicated Gmail account | n/a | App password, implicit TLS on 465. |

### What changed in the application, and why

Before rebuilding a local stack created as root, follow the [storage transition](../README.md#existing-docker-volumes). Fresh volumes use the application UID.

- **Every camera mode runs over the WebSocket** in the cloud build (`NEXT_PUBLIC_LIVE_TRANSPORT=websocket`). Detection, personal-item matching and the experimental trained classifier were previously sent one HTTP request per frame; they now run in the same ticketed WebSocket session as tracking, through the channel worker, with the same model calls (`detect_frame`, `describe_crop`, `detect_trained`) and the same frame preparation (JPEG only, at most 640×480 pixels and 1,280 on a side, re-encoded at quality 88). Results are identical to the HTTP path; the tests compare them row for row and the embeddings bit for bit. Named targets, sunscreen matching and the classifier's vote are computed in the browser from these results, as before. The session reconnects after a transient failure (worker lost, timeout, idle) up to three times with back-off, keeps one frame in flight (backpressure), drops replies that do not match the frame in flight (ordering), and stops cleanly when the page is left (cancellation). The HTTP endpoint stays for local Compose and is switched off in the cloud (`VISIONIQ_LIVE_HTTP_ENABLED=false`).
- **Deployment safeguards** ([below](#safeguards)) bound what the deployment can be made to spend, and refuse work with a clear message when a limit is reached.
- **Direct uploads.** Uploads (images, videos and video containers up to 64 MB) go from the browser straight to the API host with a single-use, two-minute ticket, so they never pass through Vercel's rewrite, whose request size limit is not documented. Everything else still goes through Vercel.
- **Direct database endpoint for `LISTEN`.** A transaction-mode pooler such as Neon's never delivers `NOTIFY`, so the relay and the notifier listen on `VISIONIQ_DATABASE_LISTEN_URL` (Neon's direct endpoint), and the migration job runs on it too. Ordinary queries keep the pooled URL.
- **Self-starting model availability.** A new deployment, or a new image, has not yet published what its runtime can run. Pages with model choices then start the runtime once and reload availability, instead of showing every model as unavailable until someone opens the Live page.
- **Consolidated ML runtime** (`visioniq.worker.combined`). One container supervises the three worker processes (analysis jobs on `default,long`, live frames on `live`, and the live WebSocket channel) plus the maintenance process. Each stays a separate process with its own crash isolation, concurrency 1 and Celery acknowledgement semantics; the supervisor restarts a crashed child with back-off and forwards SIGTERM so a running analysis finishes (up to 540 s) before the replica stops. Checkpoints are memory-mapped, so processes share one copy of the weights.
- **Event-driven dispatch that keeps the outbox.** The `analysis_jobs` row is still the outbox. PostgreSQL triggers send `NOTIFY` on commit, the relay and the notifier `LISTEN`, and a slow sweep remains as a safety net. A lost notification can only delay a job until the next sweep; it can never lose it.
- **Wake on demand.** When the ML runtime is at zero, the API (on a user action) and the relay (after dispatch) push an idempotent request onto the Redis list `visioniq:ml-wake`, which KEDA watches. The runtime renews it only while busy, so it scales back to zero by itself.
- **Quiet Celery**, **WebSocket tickets**, **attested edge** and **one-shot (`--once`) modes** for the scheduled sweep, as described in [Security](#security).

## Before you deploy

Open items that need your decision or a check only a real account can give:

1. **Model licences: your decision.** See [Licensing](#licensing). Nothing found grants or refuses hosted inference with these checkpoints for a non-commercial educational portfolio; the ImageNet access agreement limits use of the *dataset* to non-commercial research and educational purposes. Pick one of the options listed there before going public.
2. **Native AMD64 verification.** Container Apps runs `linux/amd64`. The AMD64 lock (`backend/requirements-linux-amd64.lock`) resolves and installs with hash checking, but has not run natively. `.github/workflows/amd64-verify.yml` does that on a GitHub-hosted x86_64 runner (manual trigger only). It needs your permission to push.
3. **PyTorch 2.10 or later.** 2.9.1 is installed (a patch upgrade). The remaining advisories are not reachable in this deployment ([SECURITY.md](../SECURITY.md)); 2.10+ is recommended but is a minor framework upgrade that needs your approval.
4. **Free grant for student subscriptions.** Whether Azure for Students receives the Container Apps monthly free grant is not documented. Plan with the conservative figures (no grant).
5. **Budgets on the student offer.** Check the existing subscription budget, currency, recipients and forecast alerts before changing its amount.
6. **Spending limit.** Confirm in the portal (Subscriptions → your subscription → Overview) that the spending limit is **On**. Never choose "Upgrade" or "Remove spending limit".

## Setup

These instructions are for an approved release. Do not recreate existing services. Pushes can trigger CI and Vercel deployments. Have the Azure CLI (`az`), a GitHub account with GHCR, and the Vercel, Neon and Upstash accounts ready. None needs a payment card for the plans used here.

### 1. Accounts and data services

1. **Neon:** create a project in an EU region (Frankfurt is close to Austria East). From **Connect**, copy both connection strings: the **pooled** one (host contains `-pooler`) and the **direct** one (pooling off). In both, change the scheme to `postgresql+psycopg://` and keep `sslmode=require`.
2. **Upstash:** create one Redis database in an EU region with TLS. Note the host, the password and the `rediss://default:<password>@<host>:6379/0` URL.
3. **Gmail:** create a dedicated account for VisionIQ (never your personal one), enable 2-Step Verification and create an app password. `python3 scripts/setup_mailbox.py` (without `--local`) checks the login without sending anything; it prompts in your terminal, so the password never appears in chat or shell history.

### 2. Images

Container Apps Consumption runs `linux/amd64`. Build there, not on an ARM Mac (emulated builds are slow and are not a verification):

- **Recommended:** after the AMD64 verification has passed, run the **Publish images** workflow from `main` (`gh workflow run publish-images.yml --ref main`). It builds both images on a GitHub-hosted x86_64 runner and pushes `ghcr.io/<owner>/visioniq-backend:<sha7>` and `visioniq-ml:<sha7>`.
- **From any amd64 machine** with Docker:

```sh
OWNER=shameendudekula; TAG=$(git rev-parse --short=7 HEAD)
docker build --platform linux/amd64 -t ghcr.io/$OWNER/visioniq-backend:$TAG backend
docker build --platform linux/amd64 --build-arg INSTALL_ML=true -t ghcr.io/$OWNER/visioniq-ml:$TAG backend
docker push ghcr.io/$OWNER/visioniq-backend:$TAG && docker push ghcr.io/$OWNER/visioniq-ml:$TAG
```

The backend Dockerfile picks the lock by architecture: `requirements-linux-amd64.lock` (installed with `--require-hashes`) on x86_64, `requirements-linux-arm64.lock` on aarch64, and stops on anything else. The images contain no weights and no secrets. Make both packages public (Packages → Package settings) so Container Apps can pull them without a registry secret.

### 3. Azure resources

For an existing deployment, preserve the current secrets. A first installation needs a private ARM parameters file outside the repository containing the fields listed in `deploy/azure/prepare_release.py`. Use a 0700 directory and 0600 permissions on the source file. Do not generate new signing keys over an existing installation.

After release approval, verify both GHCR digests against the reviewed native AMD64 builds and run the offline image tests. The template constructs only immutable image references. Earlier files containing `backendImage` and `mlImage` are incompatible by design. The helper requires separate SHA-256 values without prefixes, rejects the known pre-hardening pairs and unexpected overrides, and writes a new private file. It cannot attest to the provenance of another digest. Do not hand-edit or reuse stale release files.

```sh
umask 077
P="$HOME/.config/visioniq/release-$(git rev-parse --short HEAD).json"
python3 deploy/azure/prepare_release.py "$HOME/.config/visioniq/azure.parameters.json" "$P" "${BACKEND_DIGEST:?reviewed digest}" "${ML_DIGEST:?reviewed digest}"
```

Only after confirming credits, subscription and explicit authorization, review the resource changes privately. Do not proceed on unexpected deletions, secret changes, limit changes or mismatched digests. This release adds no schema migration.

```sh
az deployment group what-if -g visioniq -f deploy/azure/main.bicep -p "@$P" --result-format ResourceIdOnly
az deployment group create -g visioniq -f deploy/azure/main.bicep -p "@$P" --output none
```

Keep `inferencePaused=true` through preparation. Only after hosted use is cleared and transfer approved, stage the verified files listed in `.github/checkpoints.sha256` under `hub/checkpoints/` and the private `generated-regions-v1.data` at the models share root. Use an empty, access-controlled destination, preserve existing files, and verify hashes after transfer. The reference bank is bound to the detector and its label order. An independently regenerated bank requires a new reviewed `regionBankSha256`.

The manual models job now defaults to offline verification with a read-only mount. It hashes all three files and fits the classifier to validate the rows. A separate `downloadCheckpoints=true` deployment selects the old two-checkpoint downloader and writable mount. It requires explicit approval and does not create the bank. Return to verification mode before acceptance. Never publish the artifacts.

The backend runs as 10001:10001. [Azure Files mount options](https://learn.microsoft.com/en-us/azure/container-apps/storage-mounts) map the owner and restrict access. Test private media writes, rename, range reads and deletion with a new fixture. Check that the runtime cannot write models. Compare both loaders on actual SMB, with the same samples and CPU limits, before opening inference. If mapping fails, test `VISIONIQ_MODEL_MMAP=0` under the full memory load before adopting it.

### 4. Vercel

Import the repository with **Root Directory** `frontend`. Set these Production environment variables (mark the secret as Sensitive):

| Variable | Value |
|---|---|
| `NEXT_PUBLIC_API_URL` | `/api/v1` |
| `NEXT_PUBLIC_WS_URL` | `wss://<apiOrigin host>/api/v1` |
| `NEXT_PUBLIC_LIVE_TRANSPORT` | `websocket` |
| `NEXT_PUBLIC_DIRECT_UPLOAD_URL` | `https://<apiOrigin host>/api/v1` |
| `VISIONIQ_API_ORIGIN` | the `apiOrigin` output, for example `https://visioniq-api.<id>.austriaeast.azurecontainerapps.io` |
| `VISIONIQ_EDGE_SECRET` | the contents of `~/.config/visioniq/edge-secret` |

**Keep it private:** Settings → Deployment Protection → Vercel Authentication → **All Deployments**. On Hobby this restricts every URL of the project, including the production `*.vercel.app` URL, to your own Vercel login (Hobby also allows one shareable link and one external user). Leave it on until hosted-inference permission is established; a reviewer link is not a licence.

Only `NEXT_PUBLIC_*` values reach the browser; the edge secret is used by the routing layer only. If `VISIONIQ_EDGE_SECRET` is missing, Vercel sends the literal text `$VISIONIQ_EDGE_SECRET` and the API refuses every request, so a mistake fails closed. `webOrigin` in the Azure parameters must be exactly the Vercel production origin: it is the CORS and Origin allow-list for the WebSocket and the direct uploads.

### 5. Budget alerts

The proposed INR 500 subscription budget sends INR 100, 300 and 500 actual alerts and an INR 500 forecast alert. Only apply after confirming the billing currency and approval. Preserve the existing start date on update.

```sh
az deployment sub create -l austriaeast -f deploy/azure/budget.bicep \
  -p amount=500 contactEmail="${ALERT_EMAIL:?Set recipient}" startDate="${BUDGET_START:?Use the existing UTC start date}"
```

This creates actual alerts at 20%, 60% and 100% and a forecast alert at 100%. Verify the subscription billing currency before supplying an amount. Budget alerts do not stop usage. Keep the student spending limit enabled. Application safeguards only bound selected workloads.

### 6. Hosted acceptance checklist

Use isolated staging first. Never point a preview at live data by default. Record each result with UTC time, revision and synthetic fixture ID. Resume from existing evidence. Close browser tabs before scale-down checks and use one management-plane snapshot after 15 minutes instead of polling HTTP.

**Platform**
- [ ] `az containerapp show -g visioniq -n visioniq-ml --query properties.template.containers[0].image` names the amd64 image; the `models` job log shows both SHA-256 values verified.
- [ ] `curl -s -o /dev/null -w "%{http_code}" https://<api host>/api/v1/auth/me` returns 403 (edge secret missing); `/api/v1/health/live` returns 200.
- [ ] Leave everything idle for 15 minutes: both apps show 0 replicas (`az containerapp replica list`).
- [ ] The relay log shows `LISTEN` connected (no `listen_failed`), and a submitted job starts within seconds once the runtime is up, not after the 30 s sweep.

**Features** (start with the ML app at zero; the first action shows "Starting the inference service…")
- [ ] Use existing test accounts first. Check pending invites and the test inbox before sending anything. Reuse an existing valid verification link. Only request one new invitation or reset when missing and authorized. Confirm sign-in, session revocation and logout. Never log links or tokens.
- [ ] Image: detection, classification, segmentation, anomaly (with a contrast profile), comparison and benchmark jobs complete, results download.
- [ ] Video: upload a 60 MB video (direct upload), run detection and tracking, download results.
- [ ] Model Lab and history pages list the jobs; deleting media deletes its results.
- [ ] Live page: camera detection, tracking, named-target matching, sunscreen matching and the experimental classifier, each with results; the browser's network panel shows one WebSocket and no `POST /api/v1/live`.

**Security**
- [ ] Reloading the Live page with an old WebSocket ticket fails; reusing an upload ticket returns 401.
- [ ] An upload ticket from another origin, or with a mismatched endpoint, is refused.
- [ ] Two browsers: each sees only its own account and media.
- [ ] Send `X-Real-IP` and `X-Forwarded-For` from a client; the API logs the real address.
- [ ] Media URLs without the session return 401/404.

**Limits**
- [ ] Preserve the deployed session limit. Exercise rejection locally before any approved concurrent staging test.
- [ ] Run the quick pause: new jobs get the pause message, the ML app goes to 0 replicas and stays there; undo it.
- [ ] After the first week, compare the Container Apps metrics (replica count, memory of `visioniq-ml`) and the Upstash command count with the estimates below.

## Safeguards

All are environment settings, off in local Compose, set by `main.bicep` parameters. Each refusal has a stable error code and a message written for the person using the app.

| Parameter (`main.bicep`) | Default | Effect when reached | Message (abridged) |
|---|---|---|---|
| `mlMonthlyRuntimeBudgetSeconds` | 36000 (10 h) | The runtime meters its own uptime, idle tails included. At the cap it stops renewing its wake-up and scales in; the API refuses new jobs, fits and camera sessions and sends no wake-up until the month ends (UTC). | "This demo deployment has used its inference time for the month…" |
| `monthlyJobBudget` | 3000 | New jobs refused for the rest of the month. | "…used its analysis allowance for the month…" |
| `maxActiveJobsTotal` | 6 | Unfinished jobs across all users; new jobs refused (503, `Retry-After: 120`). | "The analysis queue is full right now…" |
| `liveMonthlyBudgetSeconds` / `liveUserMonthlyBudgetSeconds` | 7200 / 1800 | Camera time per month for the deployment / per user, charged every minute while streaming; the session ends at the cap. | "…used its live-camera time for the month…" |
| `liveMaxSessionsTotal` | 3 | Camera sessions open at once. | "The live camera is at capacity right now…" |
| `liveMaxSessionSeconds` | 300 | One camera session's length. | "Live sessions have a time limit…" |
| `apiRequestsPerMinute` | 300 | Requests per client address per minute (in the API process; no Redis commands). | 429 with `Retry-After` |
| `mailDeploymentLimit` | `100/86400` | Account emails (registration, resend, password reset) across all addresses and clients, per rolling 24 h. Counted only after the per-address and per-client limits accept a request, so a client blocked there never uses it up. Keeps the dedicated Gmail account under its daily sending quota. | 429 `deployment_limit_reached`, "This deployment has reached its limit for account emails for now…" |
| `registerDeploymentLimit` | `30/86400` | Registration requests across all clients, per rolling 24 h. | as above |
| `emailDispatchLimit` | `150/86400` | SMTP attempts across the deployment, per rolling 24 h, **retries included** (each email can take up to six attempts, so the request limit above does not bound them). Counted by the notifier in the database under an advisory lock, so the long-running notifier and the sweep job's notifier share it. Attempts are counted conservatively (every claim, including ones released before sending). At the cap, due emails wait; one that is still waiting when its registration expires (24 h) is cancelled. | Nothing for the user (the request was already accepted); the notifier logs `outbox_dispatch_cap_reached` once. |
| `registrationInviteOnly` (+ `inviteSecret`) | true | Registration needs an invitation for that address ([Invitations](#invitations)). | 403 `invitation_required` / `invitation_invalid` / `invitation_expired` |
| Upload size | 64 MB | Fixed in the application. | 413 |
| `inferencePaused` | true | Pause switch, below. | "Inference is paused on this deployment…" |

The per-user and per-workspace limits of the application (active jobs per workspace, camera sessions per user, login and registration limits) still apply.

### Invitations

Hosted registration is invitation-only (`registrationInviteOnly`, on by default in `main.bicep`). An invitation is a link signed with `inviteSecret` (HMAC-SHA256) for one email address, valid for 1 to 30 days; it needs no database table. `POST /auth/register` checks it before any rate-limit reservation, database access or email, so an uninvited request sends nothing. Existing accounts, sign-in and password reset are unaffected.

- **Bound to one address**: the address is part of the signature, not of the token, so a token works only for the address it was issued to; the verification email is still required, so a forwarded link is useless without that mailbox.
- **Replay**: a link can be used again until it expires, but only for its own address, and an existing account is never overwritten: at most it sends that address another verification email, within the per-address limits (3 an hour, 5 a day).
- **Expiry and rotation**: expired links are refused (`invitation_expired`); replacing `inviteSecret` withdraws every unused invitation at once.
- **Leakage**: the link is `https://<app>/register#invite=…&email=…`. The part after `#` is never sent to any server, so it does not appear in Vercel's or Azure's request logs; the page reads it and removes it from the address bar and history, every page sends `Referrer-Policy: no-referrer`, the API receives the token only in the request body, access logs are off, and validation errors never echo submitted values.

Issue one locally, reading `inviteSecret` from your private parameters file (the command prints only the link; nothing is sent to Azure, and the API does not have to be awake):

```sh
cd backend && python -m visioniq.core.security.invites --email reviewer@example.org --days 14 \
  --app-url https://<your-app>.vercel.app --parameters-file ~/.config/visioniq/azure.parameters.json
```

Send the link to the reviewer; it opens `/register` with the address filled in. (`az containerapp exec -g visioniq -n visioniq-api --command "python -m visioniq.core.security.invites --email … --days 14"` works too, while a replica is running.)

Every page except sign-in, registration and recovery needs an account, and direct requests to the Azure address are refused without the edge header (`edgeSecret`), so the invitation gate cannot be bypassed there. Vercel Authentication (Hobby: you plus one external user) can be added on top, but is not needed for this.

### Storage on Azure Files

Azure Files over SMB does not support hard links ([Microsoft](https://learn.microsoft.com/en-us/azure/storage/files/files-smb-protocol)). Media writes normally publish a finished temporary file with a hard link (never overwriting); on Azure Files the link fails with `ENOTSUP`, and the store instead claims the key with an exclusive create and renames the finished file over the claim. Existing objects are still never overwritten and links are still never followed. A process killed between the two steps leaves an empty file under a key that no database row refers to, so users never see it, and the orphan clean-up in the sweep job (every 3 hours, objects older than an hour) removes it. Storage failures are reported as `storage_unavailable` ("File storage is unavailable right now…").

### Pausing inference safely

- **Planned pause** (keeps sign-in, uploads, history and downloads working):
  ```sh
  az deployment group create -g visioniq -f deploy/azure/main.bicep -p @$P -p inferencePaused=true
  ```
  New jobs, fits and camera sessions are refused with the pause message, nothing wakes the runtime, and jobs already queued wait (they are not lost). A running analysis finishes, because the runtime gets SIGTERM and up to 540 s. Resume with `inferencePaused=false`.
- Use the reviewed paused parameter file from step 3. Verify every sidecar and job after rollout. Single-container updates can leave inconsistent settings.
- **Stop everything reachable from the internet**: `az containerapp ingress disable -g visioniq -n visioniq-api`. Nothing can wake either app, which also stops outside traffic keeping the API awake. Re-enable with `az containerapp ingress enable -g visioniq -n visioniq-api --type external --target-port 8000 --transport auto`.

## Measurements

These are **local measurements** on an Apple M-series MacBook Air (macOS, native processes, no Docker), with a local stand-in for each cloud piece: an edge proxy behaving like the Vercel rewrite, a KEDA-like scaler polling the wake list every 15 s, Mailpit with STARTTLS and SMTP login, PostgreSQL 18 and Redis 8.6. They are not cloud measurements: Linux containers, Azure Files and network latency to Neon and Upstash will change them. Cloud figures elsewhere in this guide are **estimates**.

### End-to-end tests

All **33 Playwright tests passed** (run 9, 3.8 minutes) against the cloud frontend build (`NEXT_PUBLIC_API_URL=/api/v1`, `NEXT_PUBLIC_LIVE_TRANSPORT=websocket`, `NEXT_PUBLIC_DIRECT_UPLOAD_URL` and `NEXT_PUBLIC_WS_URL` set to the API's own host) with the cloud safeguards switched on: HTTP live off, 300 s sessions, at most 3 sessions, camera and job allowances, queue capacity 6, inference-time budget 10 h, direct uploads on. The run started from the worst case, a new deployment: ML runtime at zero and no stored model status. The image page started the runtime itself. Browser traffic went through the edge stand-in; WebSockets and uploads went directly to the API host with tickets. No `POST /api/v1/live` request was made.

| Camera (generated video, Chromium, same machine and day) | HTTP per frame (run 10, default build) | WebSocket session (run 9, cloud build) |
|---|---|---|
| Rate | 7.65 fps | 7.65 fps |
| Frame request to result, median (p95) | 62 ms (64 ms) | 56 ms (57 ms) |
| Trained classifier, end to end, median (p95) | 65 ms (68 ms) | 58 ms (62 ms) |
| Redis commands, whole suite | 7,509 | 3,346 |

On loopback the two paths are about equally fast; the WebSocket's gain is in Redis commands (below) and in having every camera mode inside the limits of one ticketed session. The same suite also passed in full (33 of 33, run 10) against the default build with the local profile (HTTP camera, uploads through the proxy, no safeguards), confirming that local behaviour is unchanged.

The previous run (run 8, with the same code apart from the test's latency probe) passed 32 of 33; the failure was in the test itself: Chromium does not reliably report binary WebSocket frames sent as a Blob, so the test now times the round trip inside the page. Two settings differ from production, because every synthetic visitor shares 127.0.0.1: the per-address limits, including `VISIONIQ_API_REQUESTS_PER_MINUTE`, were raised for the run. Per-account limits kept their defaults, and the production per-address limits were checked separately (below).

### Live camera: Redis commands per frame, before and after

Measured with `redis-cli MONITOR` during the end-to-end runs (commands inside a Lua script count once, as Upstash bills them; connection commands are not billed):

| | Before: HTTP per frame | After: WebSocket session (cloud build) |
|---|---|---|
| Commands per frame | about 22 to 23 (Celery task message, frame and result keys, ready signal, per-session limiter): 13.0 on the frame keys alone (3,548 for 272 frames, run 10), about 22 with the broker traffic (suite total less run 9's non-camera commands) | **6** (queue push and expiry, worker pop, reply push and expiry, reply pop); **6.2** measured with the worker's idle polls included (1,744 for 283 replies in run 8; 1,783 for 289 in run 9) |
| Commands per session | none extra | about 12 (ticket, user and deployment slots, allowance checks at start and end) plus 2 a minute (camera-time charge, inference-time check) |
| One minute of camera at 6 fps | about 8,300 | about 2,250 |
| Whole end-to-end suite (33 tests) | 7,509 (run 10, HTTP camera) | 3,346 (run 9, including a cold start with no stored model status) |

Bandwidth: every frame travels through Redis to the worker, and its result comes back, so the camera allowance also bounds Upstash's 10 GB monthly bandwidth. In the tests, generated-camera frames had a median of 5.4 KB and replies a mean of 5.7 KB (a match reply carries a 2,048-value embedding). A real webcam frame (640×480, JPEG quality 88) is larger and was not measured; at an assumed 50 KB, 7,200 s at 6 fps is about 2.2 GB of frames plus up to 0.4 GB of replies.

### Idle load

| Measure | Result |
|---|---|
| Redis commands from VisionIQ with the API app awake and the ML runtime at zero (180 s) | **0**. The only commands were the scaler's `LLEN` polls (12 in 180 s at a 15 s poll). |
| PostgreSQL transactions in the same state (120 s) | 25 (relay and notifier safety sweeps every 30 s); 5 idle connections, 2 of them `LISTEN`. |
| Job creation to job start (16 jobs, `NOTIFY` dispatch) | about 10 ms. |

### Scale to zero

| Measure | Result |
|---|---|
| Wake request to scaler start (15 s poll) | 10.4 s. In the cloud the poll is 30 s, so expect 0 to 30 s. |
| Runtime start to all roles reporting (jobs, frame, live) | 0.7 to 1.2 s. Models load lazily on first use and are not in this figure. Image pull and Azure Files reads in the cloud are not measured. |
| Last activity to scale-in | 220 s (activity window, wake-request expiry, 60 s cool-down). |
| Idle replica stop after SIGTERM | 12 to 18 s, exit code 0. |
| One wake with no work | the replica ran 182 s and used about 140 Redis commands. |

### Memory and inference (PyTorch 2.9.1, macOS arm64)

| Measure | Result |
|---|---|
| Consolidated runtime, started, no model loaded (11 processes) | 554 MiB RSS, 465 MiB private |
| Peak during the full end-to-end run | 1.74 to 1.91 GiB RSS, 2.0 GiB private |
| One process holding the detector (full and live) and the classifier | 2,276 MiB peak RSS memory-mapped, 1,978 MiB copied (`ru_maxrss`) |
| Two processes sharing weights | memory-mapping saves 470 to 740 MiB of private memory; predictions bit-identical |
| Inference per image (`backend/scripts/platform_check.py`, sample photos) | detector, full size: about 1.0 to 1.25 s; detector, live size: 46 to 56 ms; classifier: about 13 ms |

The 3 GiB size of `visioniq-ml` leaves about 1 GiB of headroom over the macOS peak; check the replica's memory metric after the first real use, and move to 2 vCPU / 4 GiB if it runs close. These are ARM64 figures; the AMD64 workflow measures the same things on x86_64.

### Security checks run against the emulated cloud stack

- Direct requests to the API without the edge secret: 403. With a wrong or duplicated secret: 403. Health probes: 200.
- Production rate limits with attested client addresses: per email and address, the 6th failed login in 15 minutes gets 429; another address keeps its own budget; a spoofed `X-Forwarded-For` changes nothing.
- WebSocket and direct uploads over the API's own host (no cookies there): accepted only with a valid single-use ticket from the right origin.
- Email through Mailpit with STARTTLS and SMTP login, certificate verified against a test CA.

## Redis budget

Upstash Free allows 500K commands a month. `python3 deploy/azure/cost_model.py` gives these figures from the measured per-unit counts. Each visit is assumed to start the runtime once, run three analyses and sign in; 30% of visits use the camera for 30 s.

| Monthly sessions | No camera | 30% use the camera for 30 s (WebSocket, cloud build) | Same over HTTP, for comparison (before) |
|---|---|---|---|
| 60 | 103,200 (21%) | 123,522 (25%) | 177,720 (36%) |
| 300 | 170,400 (34%) | 272,010 (54%) | **543,000 (109%)** |
| 1,000 | 366,400 (73%) | **705,100 (141%)** | **1,608,400 (322%)** |

- **Fixed cost:** the scaler polls the wake list every 30 s, including while everything is at zero: 86,400 commands a month (17% of the quota). A 60 s poll halves it, at the cost of up to 30 s more start-up time.
- **Idle:** VisionIQ itself sends no Redis commands while idle.
- **The camera allowance caps the worst case.** At 6.2 commands a frame and 6 frames a second, the deployment's 7,200 camera-seconds a month use at most about 268,000 commands (54% of the quota), on top of the scaler's 86,400. Raising `liveMonthlyBudgetSeconds` raises that ceiling proportionally; above about 11,000 s the camera alone could exhaust the free quota.
- At 1,000 visits a month the quota is exceeded even before the camera is counted; that level of traffic needs Upstash's pay-as-you-go plan or a longer scaler poll.

## Costs

`python3 deploy/azure/cost_model.py` reproduces these figures from the Azure Retail Prices API for **Austria East**, where the deployment runs (read 28 December 2026), and the assumptions at the top of the script. Container Apps compute there costs $0.000031 per vCPU-second and $0.000004 per GiB-second, about 29% more than Sweden Central; Azure Files (transaction optimised, LRS) is $0.0577 per GB-month; Log Analytics is free for the first 5 GB, then $2.99 per GB. They are **estimates, not bills**. Plan with the **conservative** column: it assumes the Container Apps free grant does not apply to Azure for Students, which is not documented either way.

Assumptions: a visit keeps the API app busy for 8 minutes (plus the 180 s cool-down), half the visits run inference for 4 minutes (plus start-up and the about 4-minute idle tail), and the sweep job runs every 3 hours. At 300 and 1,000 sessions, 20% and 35% of visit time overlaps with another visit.

| Monthly sessions | API app hours | ML hours | **Conservative (no grant)** | With the grant, if it applies |
|---|---|---|---|---|
| 60 | 11 | 4.6 | **$3.01** | $0.20 |
| 300 | 44 | 18.5 (limited to 10) | **$10.66** without the limit | $3.59 |
| 1,000 | 119 | 50 (limited to 10) | **$28.09** without the limit | $20.91 |

**Application limits are not spending limits.** The limits below are enforced by VisionIQ itself, and they bound how much compute the *application* asks for. They are not an Azure spending cap, and nothing here guarantees a maximum bill: Azure bills whatever runs. The only hard stop is the Azure for Students **spending limit**, which disables the subscription (rather than charging a card) when the credit is used up. The budget alerts ($1, $3, $5) only notify.

**What the application's limits bound.** The ML runtime is meant not to run more than `mlMonthlyRuntimeBudgetSeconds` (10 h): an estimated **$2.11** for the ML app, plus **$1.40** for the API app running alongside and **$0.28** for the sweeps, about **$3.79** in all. At 300 or more sessions the limit is reached and inference pauses for the rest of the month with a clear message; the figures "without the limit" show what that traffic would cost otherwise.

**What they cannot bound.** The API app scales on HTTP requests, and the platform counts every request, including ones the API refuses (for example a 403 at the direct Azure address). Anything that keeps sending requests to the API host keeps one API replica running: about **$101 a month** if it never stops. Ordinary visits cost far less (11 to 119 API hours above). This is the main cost risk. It is covered by the alerts and the [ingress switch](#pausing-inference-safely), and in the end by the spending limit.

- **Target $0 to 3:** about 60 sessions a month, conservatively ($3.01), or far more if the grant applies.
- **$5 budget:** the inference limit keeps the ML side well under it; the API side depends on traffic and needs the alerts.
- **Environment management meter.** A "Management (hour)" meter ($0.10 per hour, effective 1 November 2026) applies, per the pricing page, to Dedicated profiles, private endpoints and planned maintenance. This environment has none (Consumption profile only, no VNet, no maintenance window), so it is not counted. Microsoft's billing page is ambiguous, so after the first full day check the billed meters (`az consumption usage list --start-date <day> --end-date <day> --query "[?contains(instanceId,'visioniq')].{meter:meterDetails.meterName,cost:pretaxCost}" -o table`). If it appears, it is about $73 a month: pause and investigate before going on.
- Included: Container Apps compute and requests, Azure Files (about 1.6 to 4.6 GB and the transactions), Log Analytics (under the 5 GB free tier because of the daily cap). No registry, no idle charge (nothing has a minimum replica), no public IP charge. Vercel Hobby, Neon Free and Upstash Free cost nothing within their limits.
- **Egress:** media served to visitors leaves Azure. Check the subscription's outbound data allowance before relying on it for video-heavy use.
- **Neon:** about 0.25 CU while the API app is awake, plus 5 minutes after each use and each sweep run; roughly 30 to 40 CU-hours of the 100 included at 1,000 sessions.

## When credit or quotas run out

| Limit reached | What happens | What to do |
|---|---|---|
| Azure credit used up, or the student year ends | With the spending limit on, Azure disables the subscription: the apps stop and nothing is charged to a card. How long stored data is kept afterwards is set by Microsoft's policy for the offer; export anything you need first. | Renew Azure for Students if eligible, or move. Do **not** upgrade to pay-as-you-go. |
| Budget alert at 20% / 60% / 100% | Email only. Nothing stops. | Check Cost analysis; [pause inference](#pausing-inference-safely) or disable the API ingress. |
| Inference time cap | Inference refused until the 1st (UTC); everything else works. | Nothing, or raise `mlMonthlyRuntimeBudgetSeconds` knowingly. |
| Neon 100 CU-hours or 5 GB egress | The project's compute is suspended until next month; requests fail. Data is kept. | Wait for the new month; reduce the sweep schedule. |
| Upstash 500K commands | Not documented for Free beyond "we may rate limit". Expect failed or slow Redis calls. | Check the console; the [budget](#redis-budget) keeps normal use well below the limit. |
| Log Analytics daily cap | Ingestion stops for the rest of the UTC day; the apps keep running. | None needed; it protects the free 5 GB. |
| Vercel Hobby limits | Vercel may pause the project. | Check usage in the Vercel dashboard. |

## Monitoring, backup and rollback

**Monitoring** (all free within the limits above):
- Cost: Cost Management → Cost analysis, daily; the budget alerts.
- Apps: `az containerapp logs show -g visioniq -n visioniq-ml --follow` (and `visioniq-api`); the Log Analytics workspace keeps 30 days. Useful events: `ml_runtime_started`, `ml_runtime_allowance_used`, `work_refused`, `job_refused`, `ml_wake_failed`, `listen_failed`, `app_error`.
- Replicas and memory: Container Apps → Metrics (Replica count, Memory working set bytes).
- Neon: project dashboard (compute hours, storage). Upstash: console (daily commands, bandwidth).
- Usage counters in Redis: `visioniq:usage:ml-runtime:<YYYY-MM>` (runtime seconds) and `visioniq:usage:live:<YYYY-MM>` (camera seconds).

**Backup:**
- Database: Neon Free keeps a short restore window (check the plan page); for your own copy run `pg_dump "<direct URL with postgresql://>" -Fc -f visioniq-$(date +%F).dump` from your machine before every deployment and monthly.
- Media: `az storage file download-batch --account-name <storageAccount> -s media -d ./media-backup`.
- Keep the approved artifact manifest and private originals available for restore. The default models job only verifies them.
- Secrets: kept in your private parameters file and Vercel; keep an offline copy of `~/.config/visioniq`.

**Updating and rolling back**

Use the same reviewed template and a newly prepared release file for all containers and jobs. Retain the last approved hardened file and matching images privately. On failure apply the current paused release file first. Restore a known-good hardened pair only after checking that its configuration still meets the release requirements. If no such pair exists, keep inference paused and roll forward with a fix. Preserve database state, model and media shares and subscription protections. Restore a known-good Vercel deployment only when needed. Never roll back by deleting resources or restoring a pre-hardening tag.

## Security

- **Secrets** live only in Container Apps secrets (referenced by `secretRef`), Vercel Sensitive variables and your private parameters file. None is in the repository, an image, a log or the browser bundle. The notifier never receives the application key, and the API container never receives the SMTP password (only the notifier container and the sweep job do).
- **WebSocket tickets** are 256-bit random values. Redis stores only their SHA-256 hash, bound to the session's token hash, the user and the page's `Origin`, for 30 s. Redemption is a single `GETDEL`, so a replayed ticket fails; the session is re-validated at redemption and while the socket is open, so logging out or a password change ends it.
- **Upload tickets** work the same way: obtained through Vercel with the session and CSRF token, bound to the session and to one endpoint, valid for two minutes, redeemed once with `GETDEL`, and accepted only from the configured web origin. The upload is then validated exactly like any other (type, size, decoding, per-account limits).
- **Edge attestation**: constant-time comparison; exactly one header value accepted; health probes, WebSockets and ticketed uploads are the only requests accepted without it. Production refuses to start with both `VISIONIQ_TRUSTED_PROXIES` and the edge secret, or with neither.
- **Camera sessions are isolated** per user and session: each session has its own reply list, its own worker-side state, and per-user and deployment-wide slots that are released when it ends.
- **Transport**: Upstash over TLS (`rediss://`) with trusted certificates and hostname checks for direct Redis and both Celery roles. Use a single URL with percent-encoded credentials and no query overrides. Leave CELERY_BROKER_URL, CELERY_BROKER_READ_URL and CELERY_BROKER_WRITE_URL unset. Verify the managed scaler separately, Neon with `sslmode=require`, SMTP with implicit TLS, HTTPS-only ingress (`allowInsecure: false`).
- **Unchanged protections**: cookie flags, CSRF double-submit, CORS allow-list (the Vercel origin only), Origin checks on state-changing requests and WebSockets, upload validation, rate limits and workspace isolation. Dependency advisories and their status are in [SECURITY.md](../SECURITY.md).

## Licensing

Four separate questions, checked against the official sources on 27 and 28 December 2026. This is a summary for your decision, not legal advice.

| What | Terms found | Consequence here |
|---|---|---|
| **Code** (torchvision, PyTorch) | BSD 3-Clause; the licence does not mention model weights. | Using and redistributing the code is permitted with the notice ([torchvision.md](torchvision.md)). |
| **Weights** (`fasterrcnn_resnet50_fpn_v2` COCO_V1, `resnet50` IMAGENET1K_V2) | No separate weight licence. torchvision: weights "may have their own licenses or terms and conditions derived from the dataset used for training" and "it is your responsibility to determine whether you have permission to use the models for your use case." | No explicit permission and no explicit prohibition. The weights are **not redistributed**: the default models job verifies private copies offline. |
| **Datasets** | COCO: annotations under CC BY 4.0; "The COCO Consortium does not own the copyright of the images", which are subject to the Flickr Terms of Use. ImageNet (access agreement, as reproduced on the Hugging Face gated copy; the primary image-net.org page could not be retrieved): "Researcher shall use the Database only for non-commercial research and educational purposes." Neither text addresses models trained on the data. | The dataset terms bind people who use the data; whether they extend to a model trained on it is not stated. |
| **Hosted inference** (serving results to the public) | Not addressed by any of the above. | **Unresolved.** |
| **Derived classifier** (`generated-regions-v1.data`) | Features computed by the COCO-trained detector from locally generated drawings. | Treated like the weights: never committed or published; uploaded privately. |

Explicitly licensed alternatives (checked 29 December 2026 against the publishers' own pages; none is installed or enabled, and adding one is a model change that needs approval and new verification):

| Candidate | Licence that names the weights | Training data | Notes |
|---|---|---|---|
| **RF-DETR Nano / Small** (detector) | Apache 2.0; the README says "Commercially usable under Apache 2.0... including self-hosted deployments" ([roboflow/rf-detr](https://github.com/roboflow/rf-detr)) | COCO fine-tuning; Objects365 pre-training (no published licence); DINOv2 backbone | Already in the registry with pinned SHA-256, as development-only (ADR-0004: provenance of the pre-training data not cleared). Needs the `rfdetr` package in the ML image. XL/2XL sizes are under a different licence (PML 1.0). |
| **DINOv2** (features; ImageNet linear heads) | "DINOv2 code and model weights are released under the Apache License 2.0" ([facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)) | 142 M unlabelled images; the classification heads are evaluated on ImageNet-1k | Would replace ResNet-50 for classification, matching and the trained mode; a new model, not a swap. |
| DETR-R50 (detector) | `apache-2.0` in the Hugging Face metadata only ([facebook/detr-resnet-50](https://huggingface.co/facebook/detr-resnet-50)); the archived GitHub repository does not say the checkpoints are covered | COCO 2017 | Weaker evidence than the two above. |
| ResNet-50 on Hugging Face ([microsoft/resnet-50](https://huggingface.co/microsoft/resnet-50), [timm/resnet50.a1_in1k](https://huggingface.co/timm/resnet50.a1_in1k)) | `apache-2.0` in the metadata; no licence text in the cards | ImageNet-1k | An explicit licence from the publisher, but the ImageNet terms question remains. |

An explicit weight licence is permission from the weights' publisher; it does not by itself settle what the training datasets' terms imply. ImageNet's own terms page (image-net.org) refused connections on both checks, so the ImageNet wording above comes from the access agreement as reproduced on the Hugging Face gated copy.

Options, for your decision (none is applied; the models are not replaced):

1. **Access-limited demo** while unresolved. Keep inference paused even for invited users. Access controls alone do not grant rights to host the models.
2. **Public demo with attribution and notice**, accepting the residual uncertainty documented above.
3. **Models with explicit weight licences**, after verifying their terms, as an added option alongside the current ones. This needs your approval and new verification; no model has been changed.
4. **Ask for permission or legal advice** (PyTorch/torchvision maintainers, your university) before going public.
