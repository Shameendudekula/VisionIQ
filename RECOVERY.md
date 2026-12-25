# Recovery record

## Sources and scope

The original workspace and VisionIQ-Final-Verified.zip were kept separate. The reference ZIP SHA-256 remained cc62a59b08aa4b4b2836e3283fdac6a7e50aa76226b0d0342c71b8cbfedf76b1. No historical service was started for extraction. The recovery root holds separate source snapshots, per-file hashes, extraction tooling and test evidence. Never distribute the recovery root. Only the app directory is a source candidate.

| Verified image prefix | Recovered files | Decision |
|---|---:|---|
| 59d68e7f0316 | 67 | November worker subset for comparison |
| 6a5eef1a6843 | 2 | November frontend route manifest and package metadata only |
| 6c20536fff59 | 113 | December 3 API with 106 Python source files and seven migration/configuration files. Selected as the coherent foundation |
| 22a682738102 | 27 | December 9 API comparison |
| b3e78b36f1e6 | 27 | December 9 model worker comparison |
| 8a4d1238e460 | 32 | December 17 API comparison |

Each image has a full digest and source map in the sibling baseline directory. The December 17 ZIP supplied 105 reference files. The development file history yielded 309 separately dated backups including 77 backend test and support files. Their metadata and hashes are in baseline/history.json. They do not form one buildable revision. The wider IDE, project and archive search yielded no complete repository. Desktop and Downloads were inaccessible in this session. No original Git history, complete source tarball, definitive 769-file list or independently reproducible 1,600-plus historical run was established. File counts are for the available artifacts only.

## Integration choices

| Area | Historical foundation | December 17 reference | Recovery |
|---|---|---|---|
| Identity | Modular admission, sessions, pending registration, ownership verification | Registration accepted a password before verification | Password chosen by verifier only. Added session management and purpose-bound password reset |
| Storage | Workspace ownership, validated uploads and reconciliation | Different schema and job contract | Original schema plus seven extension revisions, scoped result and media APIs |
| Mail | Leased outbox and independent notifier | Different mail path | Historical dispatcher and supervised SMTP send for both mail flows |
| Execution | Guarded job transitions, heartbeat, maintenance, legacy detector fixture | Real inference and working labs | New durable relay, ML and live queues, adapted runner, transactional artifacts and measurement samples |
| Client | Incomplete historic UI snapshots | Working Next.js application and browser suite | Adapted navigation, session and verification flow, timeline, calibration, exports and benchmarks |

[The inventory](docs/inventory.csv) records every candidate file except the inventory itself. Unchanged means exact SHA-256 identity. Adapted denotes a source-derived file. Reconstructed denotes a new implementation with a corresponding baseline path for comparison. New denotes no direct source file. Alternative snapshots remain outside the application. The original November migration files are unchanged. The worker crash harness was reconstructed. Workspace and migration tests are new. The historical video parser now has deterministic synthetic metadata fixtures because the original MP4 and MOV are missing. No media codec is supplied. The recovered tracking source was adapted into ml/motion.py with a NumPy assignment implementation. ml/tracking.py preserves the reference algorithm for comparison.

## Gaps and recovery options

No single coherent snapshot of the later server or test suite was available. Shared analysis fixtures were extracted from the recovered integration module. Account models, measurement storage and profile history have been reconstructed. The preserved WebSocket session and worker code now use the approved Faster R-CNN and NumPy tracker. The HTTP camera path is also available. Raw MP4/MOV archive retrieval and browser sampling run separately. See [the traceability matrix](docs/history/traceability.csv) for the migrated assertions.

The original encoded clip fixtures, complete migration history beyond the recovered head, Git metadata and project licence record were unavailable. The older adjustment and dataset analytics specifications cannot be established as complete from this work. The supplied source is for local review. See [licensing](docs/licensing.md).

Prefer this modular foundation over the December 17 schema reset. If a complete original archive becomes available, hash it and inspect its contents in a new read-only baseline. Compare migrations, tests and API contracts before porting any remaining work. Preserve incompatible test evidence. Never copy a different database head over a deployed revision. The full historical Git and release histories cannot be recreated from image contents.
