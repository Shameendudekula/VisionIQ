# Testing and reproducibility

See [the engineering report](../COMPLETION.md), [historical test records](history/README.md) and [audit follow-up](audit-followup.md).

### Commands

In a dedicated Python 3.12 environment install the backend project with its dev extra. Provide VISIONIQ_TEST_DATABASE_URL for a new local database ending in _test, a role allowed to create additional test databases and VISIONIQ_TEST_REDIS_URL for a dedicated Redis database 15. Use no other user's test services. Set VISIONIQ_MODEL_CACHE to a read-only directory containing hub/checkpoints with the two verified checkpoints (see the [deployment guide](deployment.md#obtain-the-model-checkpoints)). Three submission tests check these files by SHA-256 and fail without them. PyTorch is not needed: workers are simulated through Redis reports, and the one opt-in RF-DETR integration test is skipped without its ML dependencies. Install the package itself (`pip install -e '.[dev]'`), because several tests start entry points in subprocesses. Run from backend.

```sh
ruff check src migrations tests
ruff format --check src migrations tests
mypy src
python -m pytest -q -rs --tb=short
```

`test_repository_hygiene.py` checks what Git would publish. In a Git checkout it inspects tracked, staged and stageable files, so the git-ignored `.env` created by `scripts/setup.py` is allowed, while a force-added secret, key or archive fails. In a copy without Git metadata, such as a ZIP download, it walks every file and rejects any secret file it finds.

The full run uses the recovered test suite and new regression tests together. The test harness migrates the test database and creates unique schemas for stateful test groups. It retains synthetic state. The SMTP fault harness runs a local server, returns 421, verifies the scheduled delay and advances the pending event to test delivery without waiting for wall time. The killed worker is an isolated subprocess using the test detector. The reaper marks the stale job failed and a duplicate message cannot claim it. It does not kill a deployed worker.

From frontend, with Node.js 24 LTS (the version CI uses), run npm ci in a fresh directory, then npm run typecheck, npm run lint and npm run build. No code formatter is configured for the frontend; ESLint and `tsc` are the frontend quality gates. The only frontend test suite is Playwright. Install the approved Chromium runtime in a separate test cache. By default the suite targets a development stack on ports 13759, 18759 and 18059. For a stack on other ports, export the same WEB_PORT, API_PORT and MAIL_PORT values used to start it. Use a disposable stack only. These tests create and delete synthetic accounts, jobs and media and consume local mail.

```sh
./node_modules/.bin/tsc --noEmit --target es2022 --moduleResolution bundler --module esnext --skipLibCheck --strict e2e/*.ts playwright.config.ts
./node_modules/.bin/playwright test --reporter=line
./node_modules/.bin/playwright test --reporter=line -g 'generated camera|benchmark'
```

## Manual acceptance

Use a separate profile and synthetic mailbox. On localhost open Live Detection, confirm consent, select the camera and start. Verify preview, delayed annotated frames, threshold and timing on a non-sensitive scene with a recognizable object. Repeat with tracking enabled and verify that the same object keeps an ID while visible. Try denial or device loss and recovery. Stop and confirm the camera indicator switches off, then leave the page. Record device and browser, sustained FPS, errors and operator confirmation without images or tokens. This physical check requires the owner's participation and remains outstanding.

## Timing definitions

The generated camera test ignores two warmup completions. It measures 60 successful HTTP responses and 60 browser render observations. Throughput divides the 60 responses by elapsed wall time between response numbers 2 and 62. The HTTP duration is Playwright responseEnd. Browser latency uses the capture-to-canvas display value rounded to milliseconds. The median averages the two central samples. The nearest-rank P95 is the 57th sorted sample. Server inference excludes encoding, network and rendering. Cold loading, process recycling and other activity can cause long stalls.

For exact release commands see [verification](verification.md). Per-module counts are in [test-results.csv](test-results.csv).

## Live item comparison regression

Run the Playwright suite with -g 'camera|live matching rejects|live display requires|responsive navigation' against an isolated development stack with both approved checkpoints. The synthetic camera uses a canvas and actual ResNet-50 inference. It enrolls an empty background and three views each of a drawn wrapper and a small tool. It checks a different angle of each and tests rejection of a blank background, book, brush and unrelated disk. Additional checks exercise temporal filtering, low similarity, ambiguous scores and incomplete examples. Backend tests in test_live_match.py cover session and CSRF rejection, mode validation, queue dispatch and privacy.

For practical evaluation use photos or physical objects withheld from enrollment. Vary position, lighting, background and hand placement. Test known items alongside similar distractors and empty scenes and tally correct matches, false matches and abstentions separately. A generated drawing test cannot establish accuracy on real objects.

## Account interface regression

Run the account and workspace Playwright specifications against an isolated Mailpit installation. Never point automation at the real SMTP setup. The account tests exercise 320, 390, 860 and 1440 pixel viewports, reduced motion, password visibility, address correction and removal of verification and reset tokens from the URL. The workspace flow signs up synthetic users, opens local email, checks the mobile menu and tests the dashboard and labs. The notifier tests use a loopback TLS relay and synthetic credentials. These checks do not establish external inbox delivery.
