"""Application configuration, loaded from ``VISIONIQ_*`` environment variables.

Settings are validated once at startup. Production refuses to start with configuration that is
unsafe, so misconfiguration fails loudly at deploy time instead of silently at runtime.

Production rules are **per process** (:class:`ProcessRole`): each process loads its own settings
class and is held only to the rules for what it actually uses.

- :class:`Settings` (the API, and the default): secret key, exact trusted proxies, https CORS
  origins, secure cookies, no SQL echo.
- :class:`WorkerSettings` (Celery ML worker): no SQL echo.
- :class:`NotifierSettings` (email notifier): https public URL, SMTP over TLS, a valid sender on
  a non-reserved domain (the placeholder default is refused), no SQL echo, and **no** secret key
  (refused if set).
- :class:`MigrationSettings` (Alembic): nothing beyond a parseable configuration.

:class:`Settings` keeps the API's rules, the strictest set, so any code path that does not choose
a process class gets the strictest checks. Consistency rules (rate limits, session timeouts,
secret-key strength when set, proxy and URL syntax) apply to every process and environment.

The database URL has **no default** (Step 0, 2026-11-23): a process without
``VISIONIQ_DATABASE_URL`` refuses to start instead of connecting to a database it guessed.

Configuration errors never repeat the configured values. Pydantic quotes the rejected input in
its messages (a malformed URL's password, or, for a missing field, every other value it was
given), so validation errors hide their input, the URL fields are left out of ``repr()``, and
the ``get_*_settings()`` loaders turn a :class:`~pydantic.ValidationError` into a
:class:`ConfigurationError` that names only the variables and the rules they broke.
"""

import ipaddress
import os
from dataclasses import dataclass
from datetime import timedelta
from email.utils import parseaddr
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Annotated, ClassVar, Final, Literal, Self
from urllib.parse import urlsplit

from pydantic import (
    BeforeValidator,
    Field,
    PostgresDsn,
    RedisDsn,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

SECRET_KEY_MIN_LENGTH = 32
_SECRET_KEY_MIN_DISTINCT_CHARACTERS = 10
_SESSION_LIFETIME_BOUNDS = (timedelta(hours=1), timedelta(days=30))
_SESSION_IDLE_MINIMUM = timedelta(minutes=5)
# Documented per-account ceiling: at most 20 guesses (login:email + login:email_device) per shared
# window, and that window is at least one hour, so no configuration allows more than 20 per hour.
LOGIN_ACCOUNT_CEILING = 20
LOGIN_ACCOUNT_MIN_WINDOW_S = 3600
_RATE_LIMIT_MAX_COUNT = 10_000
_RATE_LIMIT_MAX_WINDOW_S = 86_400


class Environment(StrEnum):
    DEVELOPMENT = "development"
    TEST = "test"
    PRODUCTION = "production"


class ProcessRole(StrEnum):
    """Which process loaded the settings; selects the production rules (module docstring)."""

    API = "api"
    WORKER = "worker"
    NOTIFIER = "notifier"
    MIGRATIONS = "migrations"


def parse_sender_address(email_from: str) -> str:
    """The bare address in ``VISIONIQ_EMAIL_FROM`` (also the SMTP envelope sender). Raises
    :class:`ValueError` unless it is a plain ASCII address without separators."""
    _name, address = parseaddr(email_from)
    if "@" not in address or not address.isascii() or any(c in address for c in "\r\n<> "):
        raise ValueError("VISIONIQ_EMAIL_FROM must contain a valid ASCII address")
    return address


# Names reserved for documentation, testing and local networks (RFC 2606, RFC 6761, RFC 6762).
# Mail from them cannot pass SPF, DKIM or DMARC, so a production sender on one is always an
# unchanged placeholder, such as the default ``no-reply@visioniq.example.com``.
_RESERVED_SECOND_LEVEL_DOMAINS: Final = frozenset({"example.com", "example.net", "example.org"})
_RESERVED_TOP_LEVEL_DOMAINS: Final = frozenset({"example", "test", "invalid", "localhost", "local"})


def is_reserved_sender_domain(address: str) -> bool:
    """True if ``address`` (a bare address, see :func:`parse_sender_address`) is on a reserved
    domain, or on a single-label name that is not a public domain at all."""
    labels = address.rpartition("@")[2].lower().rstrip(".").split(".")
    if len(labels) < 2 or labels[-1] in _RESERVED_TOP_LEVEL_DOMAINS:
        return True
    return ".".join(labels[-2:]) in _RESERVED_SECOND_LEVEL_DOMAINS


@dataclass(frozen=True, slots=True)
class RateLimitSpec:
    """``limit`` attempts per rolling ``window_s`` seconds. Env format: ``"<limit>/<seconds>"``."""

    limit: int
    window_s: int

    def __post_init__(self) -> None:
        if not 1 <= self.limit <= _RATE_LIMIT_MAX_COUNT:
            raise ValueError(f"rate limit must be between 1 and {_RATE_LIMIT_MAX_COUNT}")
        if not 1 <= self.window_s <= _RATE_LIMIT_MAX_WINDOW_S:
            raise ValueError(
                f"rate-limit window must be between 1 and {_RATE_LIMIT_MAX_WINDOW_S} s"
            )

    @property
    def window_ms(self) -> int:
        return self.window_s * 1000

    def __str__(self) -> str:
        return f"{self.limit}/{self.window_s}"


def _parse_rate_limit_spec(value: object) -> object:
    if isinstance(value, str):
        limit, separator, window = value.strip().partition("/")
        if not separator:
            raise ValueError("expected '<limit>/<seconds>', e.g. '5/900'")
        return RateLimitSpec(limit=int(limit), window_s=int(window))
    return value


RateLimitSetting = Annotated[RateLimitSpec, NoDecode, BeforeValidator(_parse_rate_limit_spec)]


def _split_comma_separated(value: object) -> object:
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return value


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VISIONIQ_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
        # Pydantic otherwise quotes the rejected input, which can be a password (module docstring).
        hide_input_in_errors=True,
    )

    # Class-level, never configurable: an environment variable must not be able to select a
    # weaker set of production rules for the API.
    process_role: ClassVar[ProcessRole] = ProcessRole.API

    environment: Environment = Environment.DEVELOPMENT

    # ── Logging ────────────────────────────────────────────────
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["console", "json"] = "console"

    # ── HTTP ───────────────────────────────────────────────────
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:3000"],
        description=(
            "Browser origins allowed to call the API. Also the allow-list for the CSRF Origin "
            "check. Comma-separated in env vars."
        ),
    )
    enable_api_docs: bool | None = Field(
        default=None, description="Interactive API docs. Default: enabled outside production."
    )
    trusted_proxies: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        description=(
            "Addresses of reverse proxies whose X-Forwarded-For header is trusted. Empty: no "
            "forwarded header is ever trusted and IP-based rate limits are unavailable. Required "
            "in production, where only exact addresses are accepted (IPv4 /32, IPv6 /128); "
            "development and test may also list networks."
        ),
    )

    registration_invite_only: bool = Field(
        default=False,
        description=(
            "Invitation-only registration (docs/cloud-deployment.md#invitations): POST "
            "/auth/register then needs an invitation issued for that address with "
            "VISIONIQ_INVITE_SECRET (python -m visioniq.core.security.invites). Existing "
            "accounts are unaffected."
        ),
    )
    invite_secret: SecretStr | None = Field(
        default=None,
        repr=False,
        description=(
            "Signs invitations (at least 32 characters, distinct from the other secrets). "
            "Rotating it withdraws every invitation not yet used."
        ),
    )

    edge_proxy_secret: SecretStr | None = Field(
        default=None,
        repr=False,
        description=(
            "Attested edge proxy (cloud deployments behind Vercel, docs/cloud-deployment.md): a "
            "shared secret (at least 32 characters) the edge sets in X-VisionIQ-Edge on every "
            "proxied request. When set, HTTP requests without it are refused, and the client "
            "address is the edge's X-Real-IP on requests that carry it. Replaces "
            "VISIONIQ_TRUSTED_PROXIES where the proxy's address is not fixed."
        ),
    )

    # ── Security ───────────────────────────────────────────────
    secret_key: SecretStr | None = Field(
        default=None,
        description=(
            "Master key for HMAC-derived keys (CSRF, rate-limit identifiers, device cookies). "
            "Required in production; development/test use a random per-process key if unset."
        ),
    )
    session_cookie_secure: bool | None = Field(
        default=None, description="Secure cookies. Default: on in production only."
    )
    session_lifetime: timedelta = Field(
        default=timedelta(days=7), description="Absolute session lifetime."
    )
    session_idle_timeout: timedelta = Field(
        default=timedelta(hours=24), description="Session expires after this long without use."
    )
    password_hash_concurrency: int = Field(
        default=4,
        ge=2,
        le=32,
        description="Argon2 operations per process; each uses 64 MiB. Registration gets half.",
    )
    password_hash_queue_timeout_s: float = Field(default=5.0, ge=0.1, le=30)
    rate_limit_timeout_s: float = Field(default=0.5, ge=0.05, le=5)
    rate_limit_login_email_ip: RateLimitSetting = RateLimitSpec(limit=5, window_s=900)
    rate_limit_login_email: RateLimitSetting = RateLimitSpec(limit=15, window_s=3600)
    rate_limit_login_ip: RateLimitSetting = RateLimitSpec(limit=50, window_s=900)
    rate_limit_login_email_device: RateLimitSetting = RateLimitSpec(limit=5, window_s=3600)
    rate_limit_login_ip_device: RateLimitSetting = RateLimitSpec(limit=20, window_s=900)
    rate_limit_register_email: RateLimitSetting = RateLimitSpec(limit=3, window_s=3600)
    rate_limit_register_ip: RateLimitSetting = RateLimitSpec(limit=20, window_s=3600)
    rate_limit_resend_email: RateLimitSetting = RateLimitSpec(limit=3, window_s=3600)
    rate_limit_resend_ip: RateLimitSetting = RateLimitSpec(limit=10, window_s=3600)
    # Shared by registration and resend: caps how often any one address can be emailed.
    rate_limit_mail_email: RateLimitSetting = RateLimitSpec(limit=5, window_s=86_400)
    # Deployment-wide (all addresses and clients together), counted only for requests that the
    # per-address and per-client rules above accept. Off unless set; the cloud profile sets
    # them so the sending mailbox's daily quota cannot be used up by many clients at once.
    rate_limit_mail_deployment: RateLimitSetting | None = None  # register, resend and reset
    rate_limit_register_deployment: RateLimitSetting | None = None
    # The notifier's own cap on SMTP attempts (retries included), all emails together: the limits
    # above count requests, and each email can take up to six attempts. Enforced in the database
    # (the notifier has no Redis), so every notifier process shares it. Off unless set.
    email_dispatch_limit: RateLimitSetting | None = None
    rate_limit_verify_ip: RateLimitSetting = RateLimitSpec(limit=20, window_s=900)
    rate_limit_password_user: RateLimitSetting = RateLimitSpec(limit=5, window_s=900)

    # ── Email (verification) ───────────────────────────────────
    public_app_url: str = Field(
        default="http://localhost:3000",
        description=(
            "Origin of the web app, used to build links in emails (never the request Host "
            "header). Must be https:// in production."
        ),
    )
    email_backend: Literal["smtp", "file", "memory"] = Field(
        default="file",
        description=(
            "smtp: send through VISIONIQ_SMTP_*. file: write .eml files to VISIONIQ_EMAIL_FILE_DIR "
            "(development only). memory: tests only. Production requires smtp."
        ),
    )
    email_from: str = Field(
        default="VisionIQ <no-reply@visioniq.example.com>",
        description="From header of verification emails.",
    )
    email_file_dir: Path = Path("var/mail")
    smtp_host: str = ""
    smtp_port: int = Field(default=587, ge=1, le=65_535)
    smtp_username: str = ""
    smtp_password: SecretStr | None = None
    smtp_security: Literal["starttls", "ssl", "none"] = Field(
        default="starttls", description="none is allowed outside production only (e.g. Mailpit)."
    )

    # ── Notifier health (security review F14) ──────────────────
    notifier_heartbeat_file: Path = Field(
        default=Path("var/notifier/heartbeat.json"),
        description=(
            "Where the notifier records its heartbeat after every pass; `--check` reads it. One "
            "file per notifier process (each container has its own)."
        ),
    )
    notifier_backlog_alert_age_s: int = Field(
        default=600,
        ge=60,
        le=86_400,
        description="Alert when the oldest email that is due has waited longer than this.",
    )
    notifier_failed_alert_count: int = Field(
        default=1,
        ge=1,
        le=10_000,
        description="Alert when at least this many emails failed permanently in the last 24 h.",
    )

    # ── PostgreSQL ─────────────────────────────────────────────
    # Required, never defaulted: a guessed URL could reach a developer's real database.
    # repr=False here and on the Redis URLs: the URLs can carry passwords.
    database_url: PostgresDsn = Field(
        repr=False,
        description="Required. The PostgreSQL URL; there is no default (see backend/.env.example).",
    )
    # A direct (unpooled) URL for the LISTEN connections of the relay and the notifier. LISTEN
    # needs a session, which a transaction-mode pooler (Neon's "-pooler" host, PgBouncer) cannot
    # give: notifications would never arrive and dispatch would fall back to the safety sweep.
    # Unset: the database URL above, which is direct locally.
    database_listen_url: PostgresDsn | None = Field(default=None, repr=False)
    database_pool_size: int = Field(default=5, ge=1, le=50)
    database_max_overflow: int = Field(default=5, ge=0, le=50)
    database_connect_timeout_s: int = Field(default=5, ge=1, le=60)
    database_echo: bool = False

    # ── Redis / Celery ─────────────────────────────────────────
    redis_url: RedisDsn = Field(default=RedisDsn("redis://localhost:6379/0"), repr=False)
    broker_url: RedisDsn | None = Field(
        default=None, repr=False, description="Celery broker; defaults to redis_url."
    )
    worker_max_tasks_per_child: int = Field(default=100, ge=1)

    # ── Storage ────────────────────────────────────────────────
    live_max_frame_bytes: int = Field(default=1048576, ge=16384, le=8388608)
    live_max_frame_pixels: int = Field(default=1920 * 1080, ge=10000, le=8294400)
    live_frame_timeout_s: float = Field(default=10, ge=0.5, le=60)
    live_max_sessions_per_user: int = Field(default=2, ge=1, le=10)
    live_max_session_s: int = Field(default=1800, ge=10, le=14400)
    live_heartbeat_file: Path = Path("/tmp/visioniq-channel.heartbeat")
    max_video_bytes: int = Field(default=64 * 1024**2, ge=1, le=64 * 1024**2)
    model_cache: Path = Path("var/models")
    media_root: Path = Path("var/media")
    # Free-space guard (ADR-0012, point 7): uploads are refused (503) when storing one more image
    # would leave less than this on the media volume.
    media_min_free_bytes: int = Field(default=1024**3, ge=64 * 1024**2, le=1024**4)

    # ── Image uploads (owner decision D16; ADR-0013) ──────────
    # Bounded so that no setting can switch a limit off. The pixel limit stays below Pillow's own
    # decompression-bomb threshold, so VisionIQ's check always runs first.
    max_image_bytes: int = Field(default=20 * 1024 * 1024, ge=1024, le=100 * 1024 * 1024)
    max_image_pixels: int = Field(default=40_000_000, ge=10_000, le=89_478_485)
    # Uploads processed at once (reading, decoding, storing). Each can hold the body
    # (max_image_bytes) and a decoded image (up to 4 bytes per pixel) in memory.
    upload_concurrency: int = Field(default=2, ge=1, le=16)

    # ── Analysis jobs (ADR-0013; owner decisions D16 and B9 A, 2026-11-29) ─────────
    # A job fails with `timeout` once this long has passed since it started; the time includes
    # loading the model on a worker's first job. 60 s was chosen by the owner from the B7
    # measurements on macOS; Linux CPU performance is not benchmarked yet, and the value is to be
    # revisited after those measurements, never changed silently.
    analysis_deadline_s: int = Field(default=60, ge=5, le=1800)
    # Unfinished jobs (queued, running, cancelling) per workspace; a further one is refused (429).
    max_active_jobs_per_workspace: int = Field(default=2, ge=1, le=20)
    # Development and test only (refused in production): the deterministic fake detector of B9.
    analysis_fake_detector_enabled: bool = False
    # A queued job no worker has started after this long is failed as `not_started`. Default: the
    # Redis visibility timeout, after which an unacknowledged message would already have been
    # redelivered. 7,200 s approved by the owner on 2026-12-01 (B9 closure).
    analysis_not_started_after_s: int = Field(default=2 * 60 * 60, ge=300, le=24 * 60 * 60)

    # ── Maintenance process (B9: reaper and media clean-up) ─────
    maintenance_heartbeat_file: Path = Field(
        default=Path("var/maintenance/heartbeat.json"),
        description="Where the maintenance process records its heartbeat; `--check` reads it.",
    )

    # ── Health checks ──────────────────────────────────────────
    health_check_timeout_s: float = Field(default=2.0, gt=0, le=30)

    # ── Scale-to-zero deployment (docs/cloud-deployment.md) ────
    # Every default keeps the local Docker Compose behaviour; the cloud profile overrides them.
    # The job relay sweeps the job table at least this often even without a NOTIFY wake-up. At
    # most 60 s, so a dispatched job whose message was lost is re-sent on time (dispatch.py).
    relay_sweep_s: float = Field(default=0.35, ge=0.05, le=60)
    # The notifier looks for due emails at least this often (new emails also wake it by NOTIFY).
    notifier_poll_s: float = Field(default=5.0, ge=1, le=600)
    # On demand: the ML runtime may be scaled to zero. A job or live session then records a wake
    # request under `ml_wake_key` (watched by the platform's autoscaler) and model availability
    # falls back to the runtime's last published capability snapshot while no worker is running.
    ml_on_demand: bool = False
    ml_wake_key: str = Field(default="visioniq:ml-wake", pattern=r"^[A-Za-z0-9:_-]{1,64}$")
    # The ML runtime withdraws its wake request after this long with nothing to do.
    ml_idle_s: int = Field(default=180, ge=30, le=3600)
    # Local file the ML processes touch when they do work (jobs, frames, camera requests); the
    # ML supervisor reads its age to decide whether the runtime is busy, without Redis commands.
    ml_activity_file: Path = Path("/tmp/visioniq-ml.activity")
    # Safety limit: the supervisor stops renewing wake requests after this long busy without a
    # break (a message that crashes its worker on every delivery cannot keep a replica for ever).
    ml_max_busy_s: int = Field(default=2 * 60 * 60, ge=600, le=24 * 60 * 60)
    # Quiet broker mode: no Celery events, remote control, heartbeats, gossip or mingle, so an
    # idle worker sends far fewer Redis commands. Off locally (the Compose health check uses
    # `celery inspect ping`, which needs remote control).
    celery_quiet: bool = False
    # How often workers publish model status reports (their TTL is three times this).
    worker_report_interval_s: float = Field(default=8, ge=2, le=120)
    # The camera channel worker's blocking-pop timeout on its Redis queue.
    # Below the channel worker's 30 s stale-heartbeat limit (one heartbeat per poll at most).
    channel_poll_s: float = Field(default=1.0, ge=0.1, le=20)
    # Single-use WebSocket tickets (POST /live/ws-ticket): lifetime in seconds.
    live_ws_ticket_ttl_s: int = Field(default=30, ge=5, le=120)

    # ── Deployment safeguards (visioniq.core.limits; docs/cloud-deployment.md#safeguards) ──
    # All off by default (local Compose unchanged). They bound what a hosted demo can spend.
    # Refuse new jobs, model fits and live sessions, and never wake the ML runtime.
    inference_paused: bool = False
    # Unfinished jobs across every workspace (the queue's capacity).
    max_active_jobs_total: int | None = Field(default=None, ge=1, le=10_000)
    # Jobs created per calendar month (UTC) across the deployment.
    monthly_job_budget: int | None = Field(default=None, ge=1, le=10_000_000)
    # Live-camera seconds per calendar month (UTC): the deployment's, and each user's.
    live_monthly_budget_s: int | None = Field(default=None, ge=60, le=100_000_000)
    live_user_monthly_budget_s: int | None = Field(default=None, ge=60, le=100_000_000)
    # Seconds the on-demand ML runtime may run per calendar month (UTC), counted by the runtime
    # itself while it is up (idle tails included: they are billed too). When used, no wake-up is
    # sent or renewed and new jobs, fits and live sessions are refused until the month ends.
    ml_monthly_runtime_budget_s: int | None = Field(default=None, ge=600, le=100_000_000)
    # Live sessions open at once across the deployment.
    live_max_sessions_total: int | None = Field(default=None, ge=1, le=1000)
    # The per-frame HTTP endpoint (POST /api/v1/live). Off in the cloud: every camera mode then
    # runs over the WebSocket, where the live limits above apply.
    live_http_enabled: bool = True
    # HTTP requests per client address per minute, counted in the API process.
    api_requests_per_minute: int | None = Field(default=None, ge=10, le=100_000)
    # Uploads straight to the API's own address with a single-use ticket, bypassing the edge
    # proxy (visioniq.core.security.direct_upload). Off locally; the cloud profile enables it.
    direct_upload_enabled: bool = False
    direct_upload_ticket_ttl_s: int = Field(default=120, ge=10, le=900)

    @field_validator("redis_url", "broker_url")
    @classmethod
    def _redis_transport(cls, url: RedisDsn | None) -> RedisDsn | None:
        # Redis-py and Kombu interpret query parameters differently. Only accept
        # the shared secure options and canonicalize them for both parsers.
        if url is None:
            return None
        required = {"ssl_cert_reqs": "required", "ssl_check_hostname": "true"}
        if url.fragment or ";" in str(url):
            raise ValueError("use one Redis URL without fragments or broker lists")
        if url.scheme == "redis":
            if url.query:
                raise ValueError("use a plain Redis URL without query overrides")
            return url
        if any(required.get(k) != v.lower() for k, v in url.query_params()):
            raise ValueError("Redis TLS requires trusted certificates and hostname verification")
        return RedisDsn(
            str(url).split("?", 1)[0] + "?ssl_cert_reqs=required&ssl_check_hostname=true"
        )

    @field_validator("edge_proxy_secret", "invite_secret")
    @classmethod
    def _edge_secret_length(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and len(value.get_secret_value()) < 32:
            raise ValueError("must be at least 32 characters")
        return value

    @field_validator("cors_origins", "trusted_proxies", mode="before")
    @classmethod
    def _split_lists(cls, value: object) -> object:
        return _split_comma_separated(value)

    @field_validator("cors_origins")
    @classmethod
    def _normalise_origins(cls, value: list[str]) -> list[str]:
        return [origin.rstrip("/") for origin in value]

    @field_validator("trusted_proxies")
    @classmethod
    def _validate_trusted_proxies(cls, value: list[str]) -> list[str]:
        networks: list[str] = []
        for entry in value:
            if entry == "*":
                raise ValueError("VISIONIQ_TRUSTED_PROXIES must not be '*' (trusts every client)")
            # strict=True rejects ambiguous entries such as 10.0.0.1/24 (host bits set).
            network = ipaddress.ip_network(entry, strict=True)
            if network.prefixlen == 0:
                raise ValueError(f"VISIONIQ_TRUSTED_PROXIES must not contain {network}")
            # Compared after normalisation, so "10.0.0.10" and "10.0.0.10/32" are duplicates.
            if str(network) in networks:
                raise ValueError(f"VISIONIQ_TRUSTED_PROXIES lists {network} more than once")
            networks.append(str(network))
        return networks

    @field_validator("public_app_url")
    @classmethod
    def _validate_public_app_url(cls, value: str) -> str:
        try:
            parsed = urlsplit(value.strip().rstrip("/"))
            if parsed.port == 0:
                raise ValueError
        except ValueError:
            raise ValueError("VISIONIQ_PUBLIC_APP_URL contains an invalid host or port") from None
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("VISIONIQ_PUBLIC_APP_URL must be an absolute http(s) origin")
        if parsed.path or parsed.query or parsed.fragment or "@" in parsed.netloc:
            raise ValueError("VISIONIQ_PUBLIC_APP_URL must be an origin only (no path or query)")
        return f"{parsed.scheme}://{parsed.netloc}"

    @field_validator("secret_key", mode="before")
    @classmethod
    def _blank_secret_is_unset(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("secret_key")
    @classmethod
    def _validate_secret_key(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        secret = value.get_secret_value()
        if len(secret) < SECRET_KEY_MIN_LENGTH:
            raise ValueError(
                f"VISIONIQ_SECRET_KEY must be at least {SECRET_KEY_MIN_LENGTH} characters "
                "(generate one with: openssl rand -hex 32)"
            )
        if len(set(secret)) < _SECRET_KEY_MIN_DISTINCT_CHARACTERS:
            raise ValueError("VISIONIQ_SECRET_KEY looks like a placeholder, not a random value")
        return value

    @model_validator(mode="after")
    def _validate_sessions_and_limits(self) -> Self:
        low, high = _SESSION_LIFETIME_BOUNDS
        if not low <= self.session_lifetime <= high:
            raise ValueError("VISIONIQ_SESSION_LIFETIME must be between 1 hour and 30 days")
        if not _SESSION_IDLE_MINIMUM <= self.session_idle_timeout <= self.session_lifetime:
            raise ValueError(
                "VISIONIQ_SESSION_IDLE_TIMEOUT must be at least 5 minutes and at most the "
                "session lifetime"
            )
        # The per-account ceiling (login:email + login:email_device) is documented per window;
        # different windows would make that ceiling meaningless.
        if self.rate_limit_login_email.window_s != self.rate_limit_login_email_device.window_s:
            raise ValueError(
                "VISIONIQ_RATE_LIMIT_LOGIN_EMAIL and VISIONIQ_RATE_LIMIT_LOGIN_EMAIL_DEVICE "
                "must use the same window"
            )
        # Both rules share this window (checked above); a shorter one would raise the hourly rate.
        if self.rate_limit_login_email.window_s < LOGIN_ACCOUNT_MIN_WINDOW_S:
            raise ValueError(
                "VISIONIQ_RATE_LIMIT_LOGIN_EMAIL and VISIONIQ_RATE_LIMIT_LOGIN_EMAIL_DEVICE must "
                f"use a window of at least {LOGIN_ACCOUNT_MIN_WINDOW_S} seconds "
                f"(configured: {self.rate_limit_login_email.window_s})"
            )
        if self.email_backend == "memory" and self.environment is not Environment.TEST:
            raise ValueError(
                "VISIONIQ_EMAIL_BACKEND=memory is allowed in the test environment only"
            )
        combined = self.rate_limit_login_email.limit + self.rate_limit_login_email_device.limit
        if combined > LOGIN_ACCOUNT_CEILING:
            raise ValueError(
                "VISIONIQ_RATE_LIMIT_LOGIN_EMAIL + VISIONIQ_RATE_LIMIT_LOGIN_EMAIL_DEVICE limits "
                f"must add up to at most {LOGIN_ACCOUNT_CEILING} guesses per account "
                f"(configured: {combined})"
            )
        return self

    @model_validator(mode="after")
    def _validate_invitations(self) -> Self:
        if self.registration_invite_only and self.invite_secret is None:
            raise ValueError("VISIONIQ_REGISTRATION_INVITE_ONLY needs VISIONIQ_INVITE_SECRET")
        return self

    @model_validator(mode="after")
    def _validate_smtp_credentials(self) -> Self:
        """In every environment: SMTP credentials are only ever sent over TLS. With security
        ``none`` the client would send ``AUTH PLAIN`` (base64, not encryption) in the clear."""
        has_password = self.smtp_password is not None and bool(
            self.smtp_password.get_secret_value()
        )
        if self.smtp_security == "none" and (self.smtp_username or has_password):
            raise ValueError(
                "VISIONIQ_SMTP_USERNAME and VISIONIQ_SMTP_PASSWORD are only sent over TLS: set "
                "VISIONIQ_SMTP_SECURITY to starttls or ssl, or remove the credentials"
            )
        return self

    @model_validator(mode="after")
    def _validate_production(self) -> Self:
        if self.environment is not Environment.PRODUCTION:
            return self
        problems = self.production_problems()
        if problems:
            raise ValueError(f"{self.process_role.value} process: " + "; ".join(problems))
        return self

    def production_problems(self) -> list[str]:
        """Production rules for this process. :class:`Settings` is the API: the strictest set,
        and the default for any code path that does not choose a process class."""
        return [*self._shared_production_problems(), *self._api_production_problems()]

    def _shared_production_problems(self) -> list[str]:
        """Rules for every process that connects to the database with this configuration."""
        problems: list[str] = []
        for name, url in (("REDIS_URL", self.redis_url), ("BROKER_URL", self.broker_url)):
            if (
                url
                and url.scheme != "rediss"
                and (
                    self.ml_on_demand
                    or url.host not in {"localhost", "127.0.0.1", "[::1]", "redis"}
                )
            ):
                problems.append(f"VISIONIQ_{name} requires rediss:// for hosted Redis")
        if self.database_echo:
            problems.append(
                "VISIONIQ_DATABASE_ECHO must be false in production (it logs query data)"
            )
        if self.analysis_fake_detector_enabled:
            problems.append(
                "VISIONIQ_ANALYSIS_FAKE_DETECTOR_ENABLED must be false in production (the fake "
                "detector produces made-up detections)"
            )
        return problems

    def _api_production_problems(self) -> list[str]:
        problems: list[str] = []
        if "*" in self.cors_origins:
            problems.append("VISIONIQ_CORS_ORIGINS must not contain '*' in production")
        if not self.cors_origins or not all(o.startswith("https://") for o in self.cors_origins):
            problems.append("VISIONIQ_CORS_ORIGINS must list only https:// origins in production")
        if self.secret_key is None:
            problems.append("VISIONIQ_SECRET_KEY is required in production")
        if not self.trusted_proxies and self.edge_proxy_secret is None:
            problems.append(
                "VISIONIQ_TRUSTED_PROXIES is required in production (the reverse proxy's address)"
                " unless VISIONIQ_EDGE_PROXY_SECRET is set"
            )
        if self.trusted_proxies and self.edge_proxy_secret is not None:
            problems.append(
                "Set either VISIONIQ_TRUSTED_PROXIES or VISIONIQ_EDGE_PROXY_SECRET, not both"
            )
        networks = [
            entry
            for entry in self.trusted_proxies
            if ipaddress.ip_network(entry).num_addresses != 1  # anything wider than /32 or /128
        ]
        if networks:
            problems.append(
                "VISIONIQ_TRUSTED_PROXIES must list exact proxy addresses in production, not "
                f"networks: {', '.join(networks)}"
            )
        if self.session_cookie_secure is False:
            problems.append("VISIONIQ_SESSION_COOKIE_SECURE must not be false in production")
        return problems

    @property
    def api_docs_enabled(self) -> bool:
        if self.enable_api_docs is not None:
            return self.enable_api_docs
        return self.environment is not Environment.PRODUCTION

    @property
    def cookie_secure(self) -> bool:
        if self.session_cookie_secure is not None:
            return self.session_cookie_secure
        return self.environment is Environment.PRODUCTION

    @property
    def celery_broker_url(self) -> str:
        # Celery otherwise gives these precedence over the validated broker.
        if any(
            os.getenv(key)
            for key in ("CELERY_BROKER_URL", "CELERY_BROKER_READ_URL", "CELERY_BROKER_WRITE_URL")
        ):
            raise ValueError("use VISIONIQ_BROKER_URL instead of Celery broker overrides")
        return str(self.broker_url or self.redis_url)


class WorkerSettings(Settings):
    """The Celery ML worker: broker, concurrency and (from Phase 3) database and storage.
    It derives no keys, serves no HTTP and sends no email."""

    process_role: ClassVar[ProcessRole] = ProcessRole.WORKER

    def production_problems(self) -> list[str]:
        return self._shared_production_problems()


class NotifierSettings(Settings):
    """The email notifier (ADR-0010): database, SMTP, sender and public URL only.

    It must not hold the application's master secret: in production a configured
    ``VISIONIQ_SECRET_KEY`` is refused, so the key is never handed to this process by mistake;
    in development and tests the notifier discards it at startup (``backend/.env`` is shared by
    every native process)."""

    process_role: ClassVar[ProcessRole] = ProcessRole.NOTIFIER
    smtp_password_file: Path | None = Field(default=None, exclude=True, repr=False)

    @model_validator(mode="before")
    @classmethod
    def _read_smtp_secret(cls, data: object) -> object:
        """Resolve the notifier's file before the inherited TLS/credential checks."""
        if not isinstance(data, dict) or data.get("smtp_password_file") is None:
            return data
        if data.get("smtp_password"):
            raise ValueError("Configure only one SMTP password source")
        if not str(data.get("smtp_username") or "").strip():
            raise ValueError("VISIONIQ_SMTP_USERNAME is required with a password file")
        path = Path(str(data["smtp_password_file"]))
        if not path.is_absolute():
            raise ValueError("VISIONIQ_SMTP_PASSWORD_FILE must be absolute")
        try:
            if not path.is_file():
                raise ValueError
            with path.open("rb") as stream:
                raw = stream.read(4097)
            password = raw.decode("utf-8").removesuffix("\n").removesuffix("\r")
        except (OSError, UnicodeError, ValueError):
            raise ValueError("Cannot read VISIONIQ_SMTP_PASSWORD_FILE") from None
        if len(raw) > 4096 or not password.strip() or any(c in password for c in "\n\r\0"):
            raise ValueError("SMTP password file must contain one nonempty line up to 4096 bytes")
        return {**data, "smtp_password": SecretStr(password)}

    @model_validator(mode="after")
    def _validate_smtp_host(self) -> Self:
        """In every environment: a notifier told to send over SMTP needs somewhere to send. Without
        a host every email would fail and be retried until it expires; refusing to start makes the
        missing configuration visible at once (B6: the default Compose stack has no SMTP sink)."""
        if self.email_backend == "smtp" and not self.smtp_host.strip():
            raise ValueError("VISIONIQ_SMTP_HOST is required when VISIONIQ_EMAIL_BACKEND=smtp")
        return self

    def production_problems(self) -> list[str]:
        problems = self._shared_production_problems()
        if self.secret_key is not None:
            problems.append(
                "VISIONIQ_SECRET_KEY must not be given to the notifier (it does not use it)"
            )
        origin = urlsplit(self.public_app_url)
        if origin.scheme != "https":
            problems.append("VISIONIQ_PUBLIC_APP_URL must be an https:// URL in production")
        host = (origin.hostname or "").rstrip(".")
        try:
            local = not ipaddress.ip_address(host).is_global
        except ValueError:
            local = "." not in host or host.endswith((".localhost", ".local"))
        if local or any(c.isspace() or c == "\\" for c in origin.netloc):
            problems.append("VISIONIQ_PUBLIC_APP_URL must use a public hostname")
        if self.email_backend != "smtp":
            problems.append("VISIONIQ_EMAIL_BACKEND must be smtp in production")
        if not self.smtp_host:
            problems.append("VISIONIQ_SMTP_HOST is required in production")
        if self.smtp_security == "none":
            problems.append("VISIONIQ_SMTP_SECURITY must be starttls or ssl in production")
        try:
            sender = parse_sender_address(self.email_from)
        except ValueError as exc:
            problems.append(str(exc))
        else:
            if is_reserved_sender_domain(sender):
                problems.append(
                    "VISIONIQ_EMAIL_FROM must be an address on your own sending domain in "
                    "production (reserved and placeholder domains such as example.com, .test or "
                    ".invalid are refused)"
                )
        return problems


class MigrationSettings(Settings):
    """Alembic: reads only the database URL."""

    process_role: ClassVar[ProcessRole] = ProcessRole.MIGRATIONS

    def production_problems(self) -> list[str]:
        return []


class ConfigurationError(RuntimeError):
    """The process's configuration is missing or invalid. The message names the ``VISIONIQ_*``
    variables and the rules they broke, never their values, so it is safe to print and log."""


def describe_settings_error(settings_class: type[Settings], exc: ValidationError) -> str:
    """A value-free summary of a settings validation error.

    Only the variable names and the rule messages are kept: ``include_input=False`` drops the
    rejected value, and every message here is fixed text (pydantic's own, or the validators'
    above, none of which quote a URL, password or key)."""
    problems: list[str] = []
    for error in exc.errors(include_url=False, include_context=False, include_input=False):
        location = error["loc"]
        variable = f"VISIONIQ_{str(location[0]).upper()}" if location else None
        message = error["msg"].removeprefix("Value error, ")
        if variable is None:
            problems.append(message)  # a model rule; its message names its variables
        elif error["type"] == "missing":
            problems.append(
                f"{variable} is required: set it in the environment or backend/.env "
                "(see backend/.env.example)"
            )
        else:
            problems.append(f"{variable}: {message}")
    role = settings_class.process_role.value
    return f"invalid configuration for the {role} process: " + "; ".join(problems)


def load_settings[S: Settings](settings_class: type[S]) -> S:
    """Load ``settings_class`` from the environment (and ``.env``), or raise
    :class:`ConfigurationError` with a value-free message."""
    try:
        return settings_class()
    except ValidationError as exc:
        # `from None`: the original error adds nothing safe to the traceback.
        raise ConfigurationError(describe_settings_error(settings_class, exc)) from None


@lru_cache
def get_settings() -> Settings:
    """The API's settings (and the strictest rules, for any caller that does not choose)."""
    return load_settings(Settings)


@lru_cache
def get_worker_settings() -> WorkerSettings:
    return load_settings(WorkerSettings)


@lru_cache
def get_notifier_settings() -> NotifierSettings:
    return load_settings(NotifierSettings)


@lru_cache
def get_migration_settings() -> MigrationSettings:
    return load_settings(MigrationSettings)
