# Historical regression evidence

[Traceability matrix](traceability.csv) · [Manifest](manifest.json)

The eight original modules were recovered from individually dated file-history backups. originals contains their exact bytes with a .txt suffix to preserve them as evidence. pre-port contains the working copies before migration. The manifest links every original backend path to its backup identifier, timestamp, both SHA-256 values and function names. All eight executable modules remain under backend/tests. No historical function was deleted to achieve collection.

Each row links an individual function to a distinct active test and records its contract, reason, source location, archive hash and executed parametrizations. Compatible and retained denotes an unchanged function on the same contract. Applicable but requiring migration includes cases where a helper, endpoint, fixture, model, table or assertion changed. Identical function syntax alone does not establish semantic parity. The source history test checks hashes, completeness and active names. The release evidence generator additionally verifies the mapped cases in JUnit XML.

- Shared fixtures came from test_analysis_api.py. Worker status helpers publish expiring reports to isolated Redis. The real browser runs use the configured workers.
- Account events use the same transaction as the action. Password reset uses the purpose-bound registration and existing outbox. The active routes are /auth/forgot and /auth/reset.
- The original protocol, session routing and worker loop were recovered and adapted. Live tracking uses the NumPy motion implementation. The active detector is Faster R-CNN. The original RF-DETR and semantic model identifiers are outside the approved checkpoint list.
- The container route is /media/containers. The unit fixtures generate MP4 and MOV metadata. The browser suite encodes a seekable VP9 MP4 locally and checks decoded pixels after seeking. Browser sampling supplies the inference input. The relay publishes long jobs on a distinct Celery queue.
- The model catalogue has a detailed /catalog endpoint alongside the browser /models list. Performance uses run_measurements alongside the independently stored benchmark samples.
- The owner selected saved profiles using the approved methods. Profile calibration uses five or more references and normalized contrast scores. The superseded two-image PatchCore memory-bank setup and raw distance scale cannot be used with these methods. See [profile methods](../profiles.md). All six historical lifecycle functions have active counterparts and are supplemented by version, evaluation and isolation tests.
