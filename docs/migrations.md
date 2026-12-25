# Database compatibility

PostgreSQL 18 is the target. No existing development database, media volume or Redis namespace is required. Use only a separate synthetic installation for these exercises.

| Revision | Change |
|---|---|
| ee087b126d95 | Historical identity, workspace and session tables |
| 073ba82d3828 | Pending registrations, email outbox and verification tokens |
| 41b0ad6d7f96 | Private media assets |
| 15ac1e3270ef | Analysis jobs and detections |
| 7cb4c78b13fa | Theme, reset purpose, clip duration, task and type constraints, dispatch timestamp, progress, result JSON and artifact bytes |
| 46fdab231cb7 | Method catalogue and per-iteration measurements with foreign keys |
| a82f376da240 | Account preferences, security events and run observations |
| bdd76143a2af | Retry lineage |
| c7715a220db3 | Stored container metadata and constrained paths |
| d253abb60f63 | Persistent contrast profiles and calibration jobs |
| e86d0952b157 | Numbered fits and threshold revisions. Existing fit jobs are ordered by creation and ID. Pre-version inspections remain explicitly unversioned |

The first four migration files match the December 3 API image byte for byte. Seven recovery migrations extend that head. This chain cannot be applied directly to the December 17 replacement schema or an unknown later branch. Inspect alembic_version, schema and migration hashes before planning a real transition.

## Verification and rollback

The migration service runs alembic upgrade head before the services start. In the new project run alembic current and alembic check inside the API service. A missing revision, changed historical file, drift or integrity error blocks deployment. Stop writes in that isolated installation while investigating. Preserve failure evidence without connection strings.

backend/tests/test_recovered_upgrade.py creates a uniquely named local test database with the _test suffix. It upgrades to 15ac1e3270ef, inserts a synthetic user, workspace, input, job and detection, upgrades to head, checks metadata and joins the records. It deliberately violates a foreign key and verifies that a simultaneous theme change rolls back. It also checks a data-preserving downgrade and re-upgrade and proves a guarded downgrade fails atomically once extension data is present. The test needs database creation privileges and retains the synthetic database. The test harness uses isolated schemas for other transactions.

A downgrade is only suitable for a disposable copy with no extension data. The guards refuse to discard measurements or recovered data. Never force a revision stamp to suppress a failure. For a live migration first validate consistent database and media backups by restoring to a new instance. If the upgrade fails, inspect the committed head and compare counts, foreign keys and media digests on that copy before deciding whether to fix forward or switch back. A production backup restoration has not been rehearsed.

## Additional profile migration test

An extra isolated PostgreSQL probe started at d253abb60f63. It inserted two completed fits out of chronological order, a saved manual override and one legacy inspection. Upgrading to e86d0952b157 generated revisions in timestamp order and applied the override only to the latest fit. The earlier inspection still had no version. A downgrade was rejected and left both version rows and the head intact. Historical threshold edits that were never recorded cannot be recovered. The probe checks database structure and preservation with synthetic rows. The regression and browser suites exercise actual calibrated scores.
