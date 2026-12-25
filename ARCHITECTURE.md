# Architecture

The frontend uses the API under /api/v1. The API combines domain routers with a shared request context, configuration validation, CORS, CSRF, size limits and workspace dependencies. SQLAlchemy sessions and Alembic own the schema. Original authentication and media services remain responsible for their invariants.

## Request paths

| Entry | Processing |
|---|---|
| POST /auth/register, /auth/resend-verification, /auth/verify-email | Email-only initiation, durable outbox, recipient chooses credentials |
| POST /auth/forgot, /auth/reset | Same delivery infrastructure with a reset-specific registration reference |
| GET /auth/me, /auth/sessions | Current principal and active sessions. DELETE /auth/sessions/{id} revokes an owned session |
| POST /media/images, /media/videos | Validated image or sampled JPEG frames with ordered timestamps. Private objects are keyed by workspace and media ID |
| POST /media/images/{id}/analyze | Locks the workspace, checks ownership, task compatibility and unfinished-job limit, commits a queued analysis |
| GET /dashboard, /jobs, /jobs/{id}, /jobs/{id}/annotated | Workspace summaries, result detail and private exports |
| POST /jobs/{id}/cancel, /jobs/{id}/retry | Cooperative cancellation or fresh submission from a failed or cancelled job |
| GET /models, POST /calibration, POST /live | Runtime and cache availability, selected normal references, single-frame detection |

The original /analyses routes and their opt-in fake detector remain for historical contract tests. Production settings reject the fixture. The workspace uses the real pipeline under modules/analysis/jobs.py. A configuration with no weights never fabricates predictions.

## Additional contracts

| Entry | Processing |
|---|---|
| /account/preferences, /account/sessions, /account/audit and /account/storage | Owner preferences and notification defaults, browser descriptions, session revocation, redacted security events and counts |
| /notifications and /notifications/seen | Recent job status filtered by preference and a user-specific read marker |
| /catalog, /models/{key} and /system/workers | Detailed model cards, role-specific reports, workspace metrics and pseudonymous worker identifiers |
| /performance/summary, /performance/timeseries, /performance/measurements and /performance/export | PostgreSQL aggregation of job and live observations in run_measurements, separate from benchmark iteration samples |
| /analyses/{id}/export and /analyses/{id}/annotated | Private result JSON, typed CSV tables and filtered detection overlays |
| POST /media/containers and GET /media/{id}/content | Sanitized MP4 and QuickTime containers, private byte ranges and attachment downloads |
| /anomaly-profiles | [Profile lifecycle, versions, statistics, inspections, exports and evaluation](docs/profiles.md) |
| /live/ws | Origin, session and CSRF checked socket, per-user slots, worker selection, latest frame replacement, live tracking and summaries |

The WebSocket channel worker consumes its own Redis list. The client sends a start message with CSRF token, confidence and tracking request. A frame is a big-endian unsigned 32-bit sequence number followed by encoded image bytes. The worker checks format, size and dimensions before inference. Its tracker is session-specific. The API periodically revalidates the login, checks idle and total session limits and closes unresponsive workers. Close the camera before changing transport. The ordinary camera mode continues to use HTTP.

A container upload is optional and separate from the sampled input. The API walks bounded ISO BMFF box structures, reads track metadata and neutralizes udta, meta and uuid boxes. It does not transcode or certify decodability. Select an archived clip for sampling to decode it in the browser and submit JPEG samples. The worker never attempts to treat MP4 bytes as a ZIP.

## State, ownership and recovery

PostgreSQL is authoritative. The relay locks a queued job with SKIP LOCKED, sends its ID and timestamps publication. A send or commit failure can redeliver. The runner claims once and checks its token and deadline on state changes. A watchdog updates heartbeats every 15 seconds. Maintenance checks stale work at 30-second intervals. A running job stale for over 60 seconds becomes worker_lost. Cancelling work becomes cancelled. Unstarted work has a separate timeout. Interrupted execution may require explicit retry. The Compose execution limit is 900 seconds for multi-frame work. The prefork hard stop follows with a grace period.

An analysis stores structured results, optional PNG or GIF, detection rows and benchmark samples in one success transaction. Binary results in PostgreSQL simplify atomic visibility and increase database and backup size. Inputs remain in local media storage. Reconciliation repairs orphaned files after failures. A deployment with multiple hosts would need storage shared by the API, worker and maintenance processes.

The notifier polls transactional email events under a claim lease. It uses jittered retries starting at 30 seconds, delivery deadlines, a supervised SMTP child process and a health heartbeat. SQL and SMTP cannot share a transaction. Delivery can repeat after an ambiguous acknowledgement. Token redemption remains single-use.

## Inference

The model worker consumes default and long as separate Celery queues. The relay sends sampled video, tracking, reference fits, comparisons and benchmarks to long. Both queues share the model worker process, so a long task can delay an image task. The HTTP live worker consumes the live queue. Each uses one prefork child and two PyTorch CPU threads. A process caches loaded models. The API checks local SHA-256 and receives runtime versions via a short-lived Redis advertisement. The classifier and flip ensemble share weights. Model availability cannot replace an inference test.

The browser samples by seeking to media times and recording currentTime after seek. This is a playback timestamp and may differ from the decoded presentation timestamp, especially with variable frame rates. The API checks increasing finite sample times and consistent JPEG dimensions, removes source metadata, re-encodes and builds the archive itself. The archive comment encodes the duration so equal samples with different final display times have different hashes. The worker reads frames sequentially. Tracking uses a constant-velocity Kalman filter, class-aware association and high/low score passes. Weak observations can preserve identity without appearing below the visible confidence cutoff.

Live requests use one outstanding frame per user, a bounded queue and a Redis token bucket. The client captures up to 480 × 360, encodes JPEG at quality 0.82 and enforces a minimum 130 ms start interval. The server validates and re-encodes the frame and sends a random lookup ID to Celery. Redis holds short-lived frames and results. The worker uses a 192-pixel short edge, maximum 320, with 16 post-NMS region proposals. Still-image settings remain 800, 1333 and 1000 respectively. If publication fails, the API returns 503 and releases the in-flight lock. See [testing](docs/testing.md) for timing definitions and the [current report](COMPLETION.md) for measurements.

## Live display and item matching

HTTP and WebSocket live detection use the same Faster R-CNN settings. Before display or tracking, ResNet-50 checks the cropped region of a proposed book or hair drier. A book requires support from book jacket or comic book. A hair drier requires hand blower. Support must appear among the first three ImageNet classes with a score of at least 0.05 and at least half the highest score. At most two candidate crops are checked per frame in score order. Additional candidates for those labels, boxes smaller than eight pixels on either edge, and proposals without classifier support are withheld. Other labels pass through unchanged. The HTTP response includes an unconfirmed count. This can hide genuine books and hair dryers and add latency on those frames. No label is automatically replaced with another. Still images and video jobs use their existing paths.

The browser default shows a label only after two observations with a detection score of at least 0.75. Without tracking it uses a one-to-one same-label match with at least 0.35 intersection over union between adjacent boxes. With tracking it uses the label and track ID. The browser counts only tracks that passed the selected display rules. Lowering the threshold can recover more detections at the cost of more false positives. A stable incorrect label can still pass.

POST /api/v1/live with mode=match uses the same authenticated single-flight camera queue. The client transmits the largest centered square, capped at 320 pixels. A tighter 75% center crop is available before starting. The server verifies the approved ResNet-50 checkpoint and returns a unit-length 2048-dimensional feature vector from the final pooled layer. This path records timing under item_match. The same feature vector passes through the saved classifier head. The prediction field carries its top ImageNet label, score and margin over the next class. With no saved examples, the browser checks a name from the classifier catalogue against two adjacent predictions. Both must rank that name first with a score of at least 0.25 and a margin of at least 0.10. These are uncalibrated display rules. The name stays in the browser. The classifier weights never change.

Once the user saves a reference, the client switches to example matching and compares against at most six named items with up to eight views each, plus up to eight negatives. One negative and three views of an item are required. The score is the mean of the top two cosine similarities. It must reach 0.80 and beat the strongest negative or competing item by at least 0.07. Even an incomplete item can veto a close result. Two successive crops must agree before the name appears. These are engineering heuristics, without a measured real-world error rate. Avoid using the same view to both enroll and evaluate an item.
