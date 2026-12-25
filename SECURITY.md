# Security and privacy

This is a local development configuration. The example uses HTTP on loopback, an internal unauthenticated Redis service and a development mailbox. Anyone with local mailbox access can use its links. Use synthetic identities only. Ports on the same host share browser cookies. Use distinct browser profiles for parallel installations.

## Identity and authorization

- The reference accounts.py stored the password submitted at registration. In this application POST /auth/register accepts only an email address. Extra credentials are refused. A pending row grants no login. The mailbox recipient chooses a policy-compliant password using the opaque verification token. Successful verification creates the user and personal workspace in one transaction.
- Reset requests use generic responses. A reset reference binds a pending row to an active, verified user. The server rechecks the hashed token, purpose and user under lock, replaces the password and revokes sessions. An ordinary verification cannot redeem a reset token. A consumed token cannot be reused.
- Login uses device-aware admission, Redis limits and bounded password hashing. Session cookies are HttpOnly and SameSite=Lax. Secure mode uses the __Host- prefix. A separate readable CSRF value is sent in X-CSRF-Token. Origin and CSRF checks precede the request body middleware.
- Session metadata includes last activity, expiry and potentially user agent and client address. Idle and absolute expiration and explicit revocation apply. Notification housekeeping removes sessions 30 days after revocation or absolute expiry, whichever applies first.
- The API derives workspace scope from the current user. Foreign job and media IDs return 404. Images and frame samples are bounded and decoded, media paths are generated server-side and artifact downloads are private. Account deletion requires the current password. Physical files may persist pending maintenance or in backups.
- HTTP live frames are re-encoded and transferred through Redis using per-request IDs, GETDEL and a ten-second TTL. No live job history is created. Redis snapshots or host backups could still retain bytes. For sensitive deployments separate transient data from persisted broker data and implement a verified retention policy.

## Before any shared deployment

Require HTTPS, Secure cookies, a stable strong API secret, restricted origins, a trusted proxy policy, production settings, authenticated encrypted SMTP, a private broker and least-privilege database roles. The local Compose stack configures no trusted forwarding proxy. IP-based limits must be validated behind the real proxy. Enforce upstream request rate, size and time limits. Review storage quotas, credential rotation, retention, recovery drills, image privileges and dependency advisories. Review logging with real deployment settings, including error reporting. The historical account event history is incomplete.

Never publish private configuration, credentials, test evidence, caches, data volumes, screenshots or model files. The pre-commit configuration is an additional check when installed. No Git hooks were installed in this recovery. The source scan cannot establish that an unknown historical index is clean. For suspected exposure, isolate affected infrastructure, rotate credentials and revoke affected sessions through an authorized operator.


## Additional privacy boundaries

- Container storage is opt-in. The container parser removes selected metadata boxes and preserves audio and video payloads. Audio, visible identifiers and metadata outside the inspected boxes can remain. No claim of comprehensive anonymization is made.
- WebSocket tracking uses an exact Origin check, an authenticated session, CSRF validation on start, session limits and periodic reauthentication. Pending queue messages use deadlines and the queue has a 90-second inactivity expiry. HTTP and socket timing observations contain no image bytes. Redis persistence and host backups need separate retention controls.
- Profile records include private reference identifiers, scores and versions. Profile access, job admission and exports are scoped to the current workspace. Evaluation accepts explicit ground truth and excludes reference IDs. Deleting source media can remove associated profiles and inspection history.
- The security log records successful logins, reset completion, account-route session revocation and an unlinked account deletion event. This is a limited event list. The Compose environment is for local evaluation. No external penetration test or production security certification was performed.

## Live examples

Example labels and reference vectors are held in browser component memory only for the current capture. The application clears them on Stop, navigation or loss of the stream. Only the center JPEG is sent for each item comparison. The API returns a descriptor with a no-store response. Redis frame and result keys have ten-second expirations and are consumed on read. No example gallery, image or vector is saved in PostgreSQL. Timing and worker resource measurements are recorded. Treat descriptors and frames as private, including on the local broker and backups.

## Known dependency advisories (audited 25 December 2026)

Pillow was upgraded from 12.3.0 to 13.0.0, which resolves 42 of the 43 advisories reported against 12.3.0. The following advisories remain. Each was reviewed for applicability; none is exploitable through VisionIQ's documented use, and each has a mitigation or a planned fix.

| Package | Advisory | Applicability and mitigation |
|---|---|---|
| Pillow 13.0.0 | CVE-2026-137940 / GHSA-rr9w-vmjp-9cg9: ImageMath integer divide or modulo of `INT32_MIN` by `-1` crashes the process. No fixed release yet | **Not applicable.** VisionIQ never uses `ImageMath`. Uploads and frames are decoded only as JPEG, PNG or WebP (an explicit `formats=` list, or a magic-byte and format check), so the mode-`I` TIFF input the advisory needs cannot reach Pillow. Upgrade when a fixed release exists |
| PyTorch 2.9.0 (model workers only) | CVE-2026-24747 (`weights_only` unpickler memory corruption from a crafted checkpoint), CVE-2025-2999, CVE-2025-3000 and CVE-2025-3001 (`unpack_sequence`, `torch.jit.script`, `lstm_cell`), CVE-2026-4538 (pt2 loading). pip-audit skips the `+cpu` wheel, so this was checked through OSV | **Not applicable in the documented deployment.** The workers load only the two pinned checkpoints, and only after a full SHA-256 match against the official PyTorch digests. The path is fixed, users cannot upload checkpoints, and the API and channel worker mount the model volume read-only. VisionIQ does not call the other affected functions. Recommended follow-up: move to PyTorch 2.10+ with the matching torchvision once validated |
| PostCSS 8.4.31, bundled inside Next.js 15 | GHSA-qx2v-qp2m-jg93 (XSS in stringified CSS output), GHSA-6g55-p6wh-862q, GHSA-fxqj-rqcc-2cmp, GHSA-r28c-9q8g-f849 (`sourceMappingURL` file reads). npm reports one high and one moderate finding | **Build-time only.** PostCSS processes VisionIQ's own stylesheets during `next build`. It never processes user-supplied CSS, and the production server does not run it. The only fix npm offers is Next.js 16, a major framework upgrade that was not part of this release |
| pytest 8.4.2 (development only) | CVE-2025-71176 / PYSEC-2026-1845: predictable `/tmp/pytest-of-{user}` directories allow local denial of service or privilege escalation on shared UNIX hosts | **Development and CI only;** never installed in the images. Run the tests on single-user machines or CI runners. The fix is pytest 9.0.3, a major version outside the current `pytest<9` range |
