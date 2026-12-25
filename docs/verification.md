# Verification commands (historical record)

Commands ran from the separate VisionIQ-Recovery directory. Each block starts there. See [testing](testing.md) for portable invocations and the [deployment guide](deployment.md) for Compose setup. The private helpers are local wrappers outside the ZIP. Logs, credentials, local environments, weight files and the browser cache stay outside the release. All data created by verification is synthetic.

- suite runs python -m pytest from app/backend in the isolated test environment with the dedicated viq17_test PostgreSQL database and Redis database 15. The backend tests also create disposable schemas and test databases. There were no test filters, retries or continue-on-error settings on the release run.
- qa selects the isolated viq_recovery_17b project, dev Compose file and test port override. browser runs ./node_modules/.bin/playwright test --reporter=line in app/frontend with a local Chromium cache. Playwright uses one worker and zero retries.
- trial selects a fresh copy under clean25, project viq_dec19_trial on ports 13809, 18809 and 18109. verified selects extracted-final/VisionIQ with project viq_dec19_verified on ports 13789, 18789 and 18089. Both use docker compose --env-file .env with -f docker-compose.yml -f docker-compose.dev.yml. Only the trial services are stopped by the trial script. Its volumes are retained.

## Application checks

```sh
export VISIONIQ_MODEL_CACHE="$PWD/evidence/models"
./suite -q -rs --tb=short --junitxml="$PWD/evidence/dec19/regression.xml" >evidence/dec19/regression.log 2>&1
rc=$?; tail -7 evidence/dec19/regression.log; exit $rc
```

```sh
cd app/backend
export PATH="$PWD/../../evidence/typing/bin:$PATH"
ruff check src tests migrations ../scripts && ruff format --check src tests migrations ../scripts && mypy src
```

```sh
./qa config --quiet && ./qa build api model-worker live-worker channel-worker maintenance worker notifier migrate frontend >evidence/dec19/build.log 2>&1 && ./qa up -d --no-build --wait --wait-timeout 210 >evidence/dec19/up.log 2>&1 && ./qa ps -a --format '{{.Service}} {{.State}} {{.Health}} {{.ExitCode}}' >evidence/dec19/health.log && ./qa exec -T api alembic check >evidence/dec19/migration.log 2>&1 && ./qa exec -T model-worker python - < app/scripts/verify_inference.py >evidence/dec19/inference.log 2>&1
./qa exec -T model-worker python - < app/scripts/probe_features.py
```

```sh
python3.12 -B evidence/dec19/trace.py evidence/dec19/regression.xml && python3.12 -B evidence/dec19/count.py
./qa exec -T api python - <evidence/dec19/backfill.py >evidence/dec19/backfill.log 2>&1
sh evidence/dec19/trial.sh
```

The first trial.sh invocation stopped at the concurrent probe with exit 137. The following commands completed the trial with inference isolated. The database and other services had already passed health checks.

```sh
./trial exec -T api python - <evidence/dec19/trial-probe.py >evidence/dec19/trial-maintenance.log 2>&1 && ./trial stop frontend channel-worker live-worker worker mailpit notifier maintenance api postgres redis >evidence/dec19/trial-partial-stop.log 2>&1 && ./trial exec -T model-worker python - <clean25/scripts/verify_inference.py >evidence/dec19/trial-inference2.log 2>&1 && ./trial stop >evidence/dec19/trial-stop.log 2>&1
```

The corrected UI was rebuilt and verified in a separate run. The temporary QA inference workers can be stopped after their tests to keep the extracted installation separate on a constrained host.

```sh
(cd app/frontend
export NEXT_TELEMETRY_DISABLED=1 NEXT_PUBLIC_API_URL=http://localhost:18759/api/v1
npm run typecheck && npm run lint && npm run build && ./node_modules/.bin/tsc --noEmit --target es2022 --moduleResolution bundler --module esnext --skipLibCheck --strict e2e/workspace.spec.ts playwright.config.ts) >evidence/dec19/ui5.log 2>&1 && ./qa build frontend >evidence/dec19/webbuild5.log 2>&1 && ./qa up -d --no-deps --no-build --wait frontend >evidence/dec19/webup5.log 2>&1 && ./browser >evidence/dec19/browser5.log 2>&1 && ./qa exec -T api python - <evidence/dec19/retries.py >evidence/dec19/retries.log && ./browser -g 'generated camera' >evidence/dec19/camera1.log 2>&1 && ./browser -g 'generated camera' >evidence/dec19/camera2.log 2>&1 && ./qa ps -a --format '{{.Service}} {{.State}} {{.Health}} {{.ExitCode}}' >evidence/dec19/final-qa.log
```

## Source staging and archive verification

The packaging script uses exclusive creation, checks every staged file against the application tree, tests CRCs and paths, extracts into a new directory and compares bytes. The inventory excludes itself. The archive digest is stored separately so it covers the complete ZIP. The release report outside this tree records the result of the following steps.

```sh
set -e
python3.12 -B inventory.py
python3.12 -B compare.py
python3.12 -B inventory.py clean24
evidence/typing/bin/python -B audit_source.py clean24
python3.12 -B evidence/dec19/package.py
evidence/typing/bin/python -B audit_source.py extracted-final/VisionIQ
shasum -a 256 -c VisionIQ-Recovered-Final-Verified.zip.sha256
./qa stop model-worker live-worker channel-worker
sh evidence/dec19/install.sh
./qa start model-worker live-worker channel-worker
```

The extracted installation uses the following commands. Docker may reuse cached dependency and build layers. The Playwright runner uses the tested local tools against the extracted deployment. Its test sources are byte-checked against the archive.

```sh
set -e
log=evidence/dec19
test -z "$(docker ps -a --filter label=com.docker.compose.project=viq_dec19_verified --format '{{.Names}}')"
test -z "$(docker volume ls --filter label=com.docker.compose.project=viq_dec19_verified --format '{{.Name}}')"
(cd extracted-final/VisionIQ && python3.12 -B scripts/setup.py)
./verified config --quiet
./verified build >"$log/verified-build.log" 2>&1
./verified run --no-deps -T -v "$PWD/evidence/models/hub/checkpoints:/input:ro" model-worker python - <extracted-final/VisionIQ/scripts/import_models.py >"$log/verified-models.log" 2>&1
./verified up -d --no-build --wait --wait-timeout 240 >"$log/verified-up.log" 2>&1
./verified ps -a --format '{{.Service}} {{.State}} {{.Health}} {{.ExitCode}}' >"$log/verified-health.log"
cat "$log/verified-health.log"
./verified exec -T api alembic check >"$log/verified-check.log" 2>&1
./verified exec -T model-worker python - <extracted-final/VisionIQ/scripts/verify_inference.py >"$log/verified-inference.log" 2>&1
VIQ_ARCHIVE=1 ./browser >"$log/verified-browser.log" 2>&1
./verified exec -T api python - <evidence/dec18/outcomes.py >"$log/verified-outcomes.log" 2>&1
./verified exec -T api python - <"$log/maintenance_probe.py" >"$log/verified-maintenance.log" 2>&1
./verified ps -a --format '{{.Service}} {{.State}} {{.Health}} {{.ExitCode}}' >"$log/verified-after.log"
shasum -a 256 -c VisionIQ-Recovered-Final-Verified.zip.sha256
```
