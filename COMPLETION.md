# VisionIQ engineering report • 19 December 2026

> **Historical record.** This report describes verification carried out in a private recovery workspace in December 2026. Paths such as `evidence/`, and wrappers such as `./qa`, `./suite` and `./trial`, are not part of this repository. For reproducible instructions see the [README](README.md), [deployment](docs/deployment.md) and [testing](docs/testing.md).

This report covers the recovered local application. Physical webcam acceptance requires the owner's manual test results. The separate delivery report records the exact archive checksum and the installation from its extracted contents.

[Recovery](RECOVERY.md) · [Architecture](ARCHITECTURE.md) · [Security](SECURITY.md) · [Migration chain](docs/migrations.md) · [Test counts](docs/test-results.csv) · [Commands](docs/verification.md) · [Profile guide](docs/profiles.md) · [Deployment](docs/deployment.md)

## Historical regression review

The December 18 baseline had 1,618 passes, 23 failures, eight collection errors and one skip. The subsequent 1,655-pass run still had eight collection errors. Histories came from different dates and had missing imports. The [manifest](docs/history/manifest.json) preserves the source and working hashes. The [84-row matrix](docs/history/traceability.csv) lists every function, contract, reason and executed test. A hash, AST and JUnit comparison verified all 84 distinct active functions, with **37 compatible and retained, 47 applicable and migrated, zero duplicates, zero obsolete and zero unresolved** under the approved scope. They account for 119 passing parametrized cases. The additional two profile cases bring the eight modules to 121 passes.

| Module in backend/tests | Historical functions | Current passes | Missing dependency and resolution |
|---|---:|---:|---|
| test_account_api.py | 8 | 12 | visioniq.modules.account rebuilt for preferences, sessions, events, dashboard and notifications |
| test_password_reset_api.py | 5 | 5 | Account events are written synchronously. Existing identity and outbox services handle purpose-bound tokens and revocation |
| test_live.py | 31 | 48 | visioniq.modules.live restored with framed requests, session routing, worker readiness, frame replacement, expiry, authorization and live IDs |
| test_analysis_results_api.py | 12 | 16 | Shared analysis fixtures, private exports, filtered images, history, input checks and retry lineage |
| test_anomaly_profiles_api.py | 6 | 10 | Shared analysis fixtures, long-queue fits, profile ownership and inspection lifecycle plus new version and evaluation tests |
| test_media_video_api.py | 9 | 10 | Shared fixtures, generated MP4/MOV tables, private range access and long-job dispatch |
| test_model_catalog_api.py | 6 | 10 | Shared fixtures backed by Redis reports, method details, availability and isolation |
| test_performance_api.py | 7 | 10 | Shared fixtures and separate run measurements for histories, filters, exports and runtime statistics |

The last five imported tests.analysis_api_support. The shared setup came from the surviving analysis integration tests. Controlled worker reports in Redis allow failure tests without real weights. Production worker paths were exercised separately with the two approved local checkpoints. [Historical evidence](docs/history/README.md) includes unchanged originals and pre-migration working copies. The XML comparison proves execution. The per-row review identifies the behavioral differences.

## Recovery and security

Six image snapshots, the older ZIP and 309 backups yielded 682 verified source entries with overlap. All 113 selected December 3 API paths are present, including 84 byte-identical and 29 adapted files. Four historical migrations match exactly. Seven new revisions extend 15ac1e3270ef to e86d0952b157. The [comparison](docs/source-comparison.csv) and [inventory](docs/inventory.csv) cover file-level evidence. A complete 769-file tree, the historical Git index and a single revision reproducing the earlier 1,600-plus result were unavailable.

- The modular FastAPI application uses PostgreSQL transactions, Redis and Celery. The Next.js application and inference kernels were adapted from the December reference. Credentials are selected by the verifying mailbox owner. Tests cover token reuse, reset, revoked sessions, origin checks, CSRF, account boundaries and private media.
- The transactional email outbox, claim leases, backoff and notifier are active. A local SMTP fault harness returned 421 and recovered for registration and password reset. Browser flows use a real development mailbox. Public email delivery remains untested.
- Heartbeats, deadlines, cancellation, duplicate delivery, claim fencing, failure of a test subprocess and media reconciliation have regression tests. The default and long queues share one model worker. HTTP live inference and WebSocket tracking have separate workers. Long jobs can delay ordinary jobs.
- A populated synthetic database upgraded from the historical head. Identity, workspace, image, job and detection joins survived. Tests check failed foreign keys, rollback, downgrade guards and re-upgrade. A second database at d253abb60f63 contained two prior fits and an inspection. The backfill ordered both fits, retained the latest manual threshold, preserved the unversioned inspection and refused to downgrade over the resulting history. See backfill.log. No historical volume was attached. A different schema needs its own migration review.
- Local HTTP, Mailpit and internal Redis are for isolated evaluation. See [privacy boundaries](SECURITY.md) and [licensing](docs/licensing.md) before wider use. No external deployment, production certification, Git operation changing history or redistribution of checkpoints is included.

## Anomaly profiles

The API and UI support creating, viewing, renaming, deleting, fitting and refitting profiles. Choose 5–32 distinct normal images. Both local and global contrast remain available without a profile. A fit stores the per-image scores, count, range, mean, standard deviation, method parameters, reference P95 and decision threshold. A refit or manual threshold change creates a new revision. Each new inspection pins the version, fit and threshold. Jobs provide a score, decision, thresholded fraction, bounds, PNG heatmap and JSON. Profile exports contain revision and inspection history.

Tests cover unavailable workers, invalid inputs, busy fits, cancellation, refit, stale versions, double execution, privacy, cross-workspace attempts, exports and reference cleanup. Label evaluation requires distinct held-out inputs, both classes and a common revision. Synthetic labels test the arithmetic only. Deleting a profile or its reference media can cascade through history. Pre-version threshold edits cannot be reconstructed.

The principal source files for this work are backend/src/visioniq/modules/analysis/profiles.py, models.py, runner.py and jobs.py, modules/media/repository.py under the same package, backend/migrations/versions/20261218_d253abb60f63_profiles.py and 20261219_e86d0952b157_calibrations.py, frontend/src/components/Profiles.tsx, CalibrationHistory.tsx, Lab.tsx and Results.tsx, and frontend/src/app/jobs/[id]/page.tsx. Tests are in backend/tests/test_anomaly_profiles_api.py, test_analysis_results_api.py, test_recovery_results.py and frontend/e2e/workspace.spec.ts.

The historical two-image PatchCore example, Wide ResNet memory bank and distance thresholds above one are specific to another algorithm. The selected contrast methods calibrate normalized scores. PatchCore compatibility is not claimed. A separate [offline probe](scripts/probe_features.py) extracted 2048 × 7 × 7 maps per example using the existing ResNet-50 with no new dependencies. Repeated forwards were identical on the tested CPU. The [probe record](docs/profiles.md) includes two illustrative distances. No labelled industrial evaluation set was provided. Defect accuracy, industrial reliability and feature-based thresholds remain unvalidated.

## Verification results

| Check | Result | Private evidence in evidence/dec19 |
|---|---|---|
| Entire backend | 1,777 passed, zero failures, zero collection errors and one skip in 364.18 seconds | regression.log and regression.xml |
| Authentication and authorization | 184 passes across account API, four auth API suites, password reset, workspace access and both CSRF modules | regression.xml |
| Durable mail | 139 passes across dispatcher database, notifier, notifier health and supervised SMTP tests. Additional fault and recovery cases are in test_recovery_delivery.py | regression.xml |
| Workers | 41 passes across analysis reaper, runner and maintenance. Fresh service reconciled a stale running job as worker_lost and a cancelling job as cancelled in one observed second | trial-maintenance.log |
| Database | 29 passes across identity verification and media migrations, ORM metadata and populated upgrade. Alembic reported no pending upgrade operations | trial-check.log |
| Media | 328 passes across the six media modules, recovery media and local storage | regression.xml |
| Profiles | All ten cases in test_anomaly_profiles_api.py passed. Eight are derived from six historical functions. Both methods have additional history, evaluation and isolation coverage. The separate historical profile input test in test_analysis_results_api.py also passed | regression.xml |
| Live | All 48 test_live.py cases passed. Chromium confirmed one persistent clock ID across at least five WebSocket results, permission denial and stream shutdown | regression.xml, browser5.log |
| Backend quality | Ruff lint and format across 252 files, strict mypy on 147 application files | quality2.log |
| Frontend | TypeScript project and strict e2e check, ESLint, production Next.js build and 18 static pages | ui5.log, webbuild5.log |
| Browser | 20 passed (3.2m) on Chromium including the existing calibration and new saved-profile workflows. No configured retries | browser5.log |
| Docker | Fresh independent source installation, offline import, all eleven services healthy, migration exited 0, checksums validated. Final frontend rebuilt after the installation trial | trial-health.log, trial-inference2.log, final-qa.log |
| Hygiene | Allowlisted files, per-file hashes, 16 refused and six permitted ignore and hook examples. No Git index was available | inventory and audit_source checks |

The totals above are subsets or distinct runs. They must not be added together as coverage. The single skip is the opt-in legacy RF-DETR integration at backend/tests/test_ml_rfdetr.py line 26. The pytest environment lacks its ML dependency group. RF-DETR and its weights are outside the approved scope. No historical test was filtered from the pytest command. The source [results by module](docs/test-results.csv) have the complete counts.

## Issues found during verification

The first profile browser test lost its open controls during upload. After correcting that, the previous calibration panel and saved profiles could share a React key. They now have separate keys. A slow library fetch could expose the preceding image immediately after upload, and the calibration service correctly rejected repeated media. The client now keeps the server-confirmed upload selected during refresh. Regression checks hold back the library response and check that selected IDs match uploads. These changes are in frontend/src/components/Lab.tsx and frontend/e2e/workspace.spec.ts.

Under overlapping trial inference and browser load, a probe exited 137 and the worker logged SIGKILL. A retried job did not finish within its 45-second assertion. Maintenance subsequently recorded failed / worker_lost with a finish time and no stale active jobs. The host had about 7.75 GiB assigned to Docker. Resource contention is plausible but the precise kill cause was not established. The standalone probe and unchanged retry assertion passed sequentially. Run one inference installation at a time on this host. Interrupted jobs require explicit retry or profile refit. The failed attempts remain recorded in firstprofile.log, browser.log, browser3.log and trial-inference.log.

## Computer vision measurements

| Workflow | Measured observation and limitations |
|---|---|
| Detection and classification | Chromium numbered clock confidence 0.9988. Top of five ImageNet predictions was analog clock at 0.2099. The separate offline probe gave clock 0.9995 live and 0.9986 still. A plain outline was misclassified as kite by still detection |
| Segmentation | Four regions on the browser example. RGB k-means groups similar colours. Semantic masks are excluded |
| Contrast | Both baselines, saved profile reload and refit, version 3 inspection, synthetic label evaluation and JSON exports. The PNG represents colour deviations |
| Video and tracking | Browser decoding, three sampled frames, one persistent tracked identity, GIF and WebM, private MP4 range and pixel verification after a seek. MOV metadata is separately tested. The browser codec determines what will play. Metadata cleaning changes some container bytes |
| Model and performance labs | ResNet-50 plain and flip averaging share one checkpoint. A separate single-image benchmark with one warmup and 20 timed iterations measured 52.16 ms mean, 51.03 ms median, 56.31 ms P95 and 18.86 images/s including local pre- and postprocessing. This is inference timing on one generated input |

### Processed HTTP live frames

Apple M5 host with Linux ARM64 containers, Docker reporting ten CPUs, two PyTorch CPU threads per worker. The browser received real Faster R-CNN results for generated Chromium video. Two initial frames are discarded. Each run then uses 60 completed frames, wall-clock arrival intervals, the median of sorted values 30 and 31 and the 57th observation for P95. Capture-to-canvas includes encoding, HTTP, queueing, inference and rendering. The displayed cumulative status includes startup. WebSocket tracking has separate functional coverage.

| Run | FPS | Mean inference ms | HTTP median / P95 ms | Capture-to-canvas median / P95 ms |
|---|---:|---:|---:|---:|
| Full browser suite | 3.86 | 226.77 | 223.61 / 370.68 | 239.0 / 375.0 |
| Repeat 1 | 2.64 | 258.74 | 263.14 / 496.74 | 272.5 / 512.0 |
| Repeat 2 | 2.87 | 245.33 | 238.96 / 417.58 | 252.0 / 430.0 |
| Earlier run with other workflow failures | 3.03 | 236.49 | 239.22 / 408.12 | 251.5 / 426.0 |

Throughput varied. These samples do not establish sustained 5 FPS. CPU inference accounts for much of the observed latency. The live detector uses a 192-pixel short edge and 16 post-NMS proposals, which can miss crowded or small objects. The [licensing notes](docs/licensing.md) describe the excluded alternatives. No additional models were downloaded.

## Manual acceptance

Open Live Detection on localhost in a separate browser profile. With a non-sensitive scene, check consent, live overlays, track continuity, permission denial, recovery and release of the physical camera indicator after Stop and page exit. Record device, browser, sustained processed FPS, latency and any errors without sharing images or tokens. See [testing](docs/testing.md). Simulated video cannot establish physical camera operation. Owner verification is pending.
