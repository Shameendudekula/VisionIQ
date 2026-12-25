# Local deployment

Use Docker Compose v2 with support for service health conditions and --wait, Docker Desktop with Linux containers, and Python 3 for secret generation. The tested host was Apple Silicon running Linux ARM64 containers. Other platforms have not been verified. Python dependencies have an ARM64 constraints file. Node installs use package-lock.json. Build with network access to the configured software registries. Model checkpoints are not part of this repository. Download them yourself as described below.

## Start a new independent copy

Use the root of a fresh clone. Pick an unused project name and free ports. Never attach an existing volume. If another VisionIQ stack is running on this host, use different ports and a separate browser profile.

```sh
export COMPOSE_PROJECT_NAME=viq_local_example
export WEB_PORT=13829 API_PORT=18829 MAIL_PORT=18129
python3 scripts/setup.py
docker compose -f docker-compose.yml -f docker-compose.dev.yml build
```

The setup script exclusively creates a private local configuration with random application and database secrets. Keep it private and persistent. In a previously configured copy omit that step.

### Obtain the model checkpoints

VisionIQ uses two pretrained torchvision checkpoints. They are published by the PyTorch project, not by VisionIQ, and are never committed to this repository. Review the [model and data terms](licensing.md) before downloading. Download them into a directory outside the source tree and verify the SHA-256 values:

```sh
export WEIGHTS_DIR="$HOME/visioniq-weights"
mkdir -p "$WEIGHTS_DIR" && cd "$WEIGHTS_DIR"
curl -fLO https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth
curl -fLO https://download.pytorch.org/models/resnet50-11ad3fa6.pth
shasum -a 256 -c - <<'SUMS'
dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf  fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth
11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca  resnet50-11ad3fa6.pth
SUMS
cd -
```

Both lines must report `OK`. The files are 175,221,657 and 102,540,417 bytes. The same digests are pinned in `backend/src/visioniq/ml/catalogue.py`, and the importer checks them again.

### Import the checkpoints and start

Run the following from the repository root in the same shell.

```sh
docker compose -f docker-compose.yml -f docker-compose.dev.yml run --rm --no-deps -T \
  -v "${WEIGHTS_DIR:?set approved checkpoint directory}:/input:ro" \
  model-worker python - < scripts/import_models.py
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d --no-build --wait --wait-timeout 240
docker compose -f docker-compose.yml -f docker-compose.dev.yml ps -a
docker compose -f docker-compose.yml -f docker-compose.dev.yml exec -T api alembic check
```

The importer verifies full SHA-256 values before publishing and refuses to replace existing weights. Missing or invalid weights block neural inference. The importer and migration containers should exit successfully. Expect eleven healthy long-running services. Use http://localhost:13829 for the application, http://localhost:18129 for Mailpit and http://localhost:18829/api/v1/health/ready for readiness. Use localhost consistently. API origin is baked into the frontend build. Rebuild the frontend after changing the API or Mailpit port. Only the development override supplies the local mailbox link on the sign-in and recovery screens. Registration starts with an email address. Open the newest verification message for this installation, then enter your display name and choose a password of at least 15 characters. Accounts are separate across installations.

start.sh is a shortcut for setup, build and launch with the development override. It does not import weights. The independent WebSocket worker serves tracked sessions. The default and long queues share one model worker. Default ports are 13759, 18759 and 18059. The base file requires external SMTP configuration in the absence of the Mailpit override. It is not a hardened production deployment. PostgreSQL and Redis have no published ports in either distributed file. The optional experimental classifier data is installed separately; see [the experimental classifier guide](experimental-classifier.md).

For a new installation check the migration exit code before diagnosing API health. Check worker heartbeats, available cache digests and queue state before retrying jobs. Never output complete Compose configuration or environment dumps. Preserve volumes and investigate a failed migration using [the migration guide](migrations.md).

## Dedicated Gmail sender without a custom domain

A dedicated consumer Gmail account can send verification and reset mail under the display name **VisionIQ No Reply**. Recipients can see the Gmail address and can reply to it. The display name does not disable replies.

Use a separate Gmail account you control. Enable 2-Step Verification and generate an [app password for VisionIQ](https://support.google.com/accounts/answer/185833?hl=en) if your account permits it. Keep your regular password, app password and verification codes private. The setup command prompts in a terminal and checks authentication with [Gmail SMTP over TLS on port 465](https://developers.google.com/workspace/gmail/imap/imap-smtp). The login check submits no messages.

### First inbox test on this Mac

With Docker Desktop running and both checkpoints downloaded and verified, execute the following from the repository root in a private terminal.

```sh
python3 scripts/setup_mailbox.py --local
```

The first run asks for the dedicated Gmail address and its app password. It saves the credential as an owner-only file under `~/.config/visioniq/gmail` outside the source tree. Treat the whole directory as sensitive. The launcher builds the full workspace and verifies both checkpoints before starting the services. On first startup, set WEIGHTS_DIR to the folder containing the two verified files. Without WEIGHTS_DIR the importer can only reuse verified files already in this project's model volume. It never replaces existing weights. A missing or invalid checkpoint stops startup with a diagnostic. This independent Compose project has its own PostgreSQL and Redis data, API, notifier, frontend, dispatcher, inference, tracking and maintenance workers. Expect ten healthy services and a completed migration. Existing development, QA and archived installations remain separate. Rerunning the command reuses this test installation and its saved settings.

Open [registration](http://localhost:13869/register) in a private browser window to avoid sharing localhost cookies. Register a **different inbox you control**. Check the real inbox and spam folder. Open the link on this Mac while the test app is running. Set your display name and password, log in, then check that the link cannot be used again. The address and session belong to this isolated installation. Remote users need a public HTTPS deployment. Do not mix this profile with the Mailpit override or connect an existing test outbox to a real sender.

To stop this test stack and keep its data, use the same application directory and a shell without project overrides.

```sh
cfg="$HOME/.config/visioniq/gmail"
docker compose --env-file "$cfg/sender.env" --env-file "$cfg/local.env" \
  -f docker-compose.yml -f docker-compose.mailbox.yml stop
```

### Existing public HTTPS installation

For sender setup alone, omit `--local`. If already configured, reuse `sender.env`. On the deployment host use `--env-file "$HOME/.config/visioniq/gmail/sender.env"` in place of `--env-file /dev/null` in the public deployment commands below. Set the public origin, trusted proxy, production database and application secrets separately. Never use `local.env` for the public deployment. For another host, provision the app password in that host's secret store and set the correct absolute path there.

To rotate the credential, provision a new app password, replace the contents of the protected `smtp-password` file privately, recreate the notifier, verify delivery and revoke the superseded credential. The setup command will not overwrite existing settings.

## Deliver verification mail to real inboxes

Use the SMTP override only on the installation served by your public HTTPS address. An account created on that installation belongs to its database. Pointing a local signup form at a different installation's verification page will produce an unusable link. The local start script uses Mailpit and cannot send Internet mail.

Use the deployment's secret manager to supply the existing APP_KEY and PG_PASSWORD and provision a dedicated SMTP credential. Protect the password file outside the source and build directories. Make it readable only by the deployment identity and mount it only in the notifier. Store one UTF-8 line of at most 4096 bytes including any final newline. Do not export the password, paste it into a command, or put it in a Compose file. Recreate the notifier after rotation.

Set these variables in the deployment environment. Never mix the SMTP and development overrides.

| Variable | Required value |
| --- | --- |
| VISIONIQ_PUBLIC_APP_URL | Canonical public HTTPS origin with no trailing slash, path, query, credentials or fragment. Use the same origin for the browser and API. |
| VISIONIQ_TRUSTED_PROXIES | Comma-separated exact trusted proxy IP addresses as seen by the API. |
| VISIONIQ_EMAIL_FROM | Provider-approved sender address, including a dedicated mailbox authenticated with its provider. |
| VISIONIQ_SMTP_HOST | SMTP server hostname matching its TLS certificate. |
| VISIONIQ_SMTP_PORT | Provider port, typically 587 for STARTTLS or 465 for implicit TLS. |
| VISIONIQ_SMTP_SECURITY | Use `starttls` (default) or `ssl` for implicit TLS. |
| VISIONIQ_SMTP_USERNAME | SMTP authentication username. The current transport supports password authentication with PLAIN or LOGIN over TLS. |
| VISIONIQ_SMTP_PASSWORD_FILE | Absolute host path of the dedicated credential file. Compose mounts this at `/run/secrets/visioniq_smtp_password`. |

Configure the existing TLS reverse proxy to preserve the host, origin and request path. Replace incoming X-Forwarded-For with the verified client address. Route `/api/v1/` including WebSocket upgrades to the API, and route all other requests including `/verify-email` and `/reset` to the frontend. Protect both upstream ports from direct access. Do not enable provider link tracking or rewriting for these messages. The token must reach the browser intact in the URL fragment.

Validate in a separate deployment project. Use a fresh database for a new installation. Never connect real SMTP to a development or historical outbox. Review pending messages before any authorized switch, since the notifier processes queued registration and password reset messages immediately. With the deployment inputs exported, these commands validate the merge and build the three affected services without starting delivery.

```sh
docker compose --env-file /dev/null -p "${COMPOSE_PROJECT_NAME:?select the deployment project}" \
  -f docker-compose.yml -f docker-compose.smtp.yml config --quiet
docker compose --env-file /dev/null -p "${COMPOSE_PROJECT_NAME:?select the deployment project}" \
  -f docker-compose.yml -f docker-compose.smtp.yml build api notifier frontend
```

Compose checks the required parameters. The API and notifier validate their own configuration at startup. The frontend embeds the origin at build time. Rebuild whenever the public origin changes. Use this same pair of Compose files throughout the deployment. These settings cover email and browser authentication. Review the rest of the infrastructure separately before public exposure.

After authorized deployment, register a fresh address under your control on the public app. A 202 response acknowledges the request without revealing whether the address already exists. Confirm arrival in the real inbox and check the sender and HTTPS hostname. Open the link within 24 hours, set your name and password, log in and confirm that reusing the link fails. If mail is missing, check notifier health, provider acceptance and bounce events, sender authorization and spam filtering. Never share credentials, full links or tokens in diagnostic reports.
