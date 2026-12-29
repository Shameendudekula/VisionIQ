"""Login and registration admission: rate limiting and settlement around the expensive steps
(docs/security.md#login-and-registration-admission). No HTTP and no SQL: routes compose it.

Login (two stages)::

    async with admission.login(email=..., client=..., device_token=...) as attempt:  # stage 1
        user = await repository.get_by_email(email)            # PostgreSQL, only after stage 1
        confirmed = await attempt.confirm(UserCredentials.of(user) if user else None)  # stage 2
        result = await confirmed.verify(password)              # Argon2, only after stage 2
        if result.outcome is LoginOutcome.VERIFIED:
            ...create the session...
            confirmed.session_issued()

- Stage 1 (before any database access): resolve the client IP policy, choose the provisional path
  from the device token's MAC, and atomically reserve that path's rules (device path falling back
  to the normal path). Production requests without a reliable client IP are rejected here.
- Stage 2 (after the lookup): a device-path attempt whose token epoch does not match the account's
  current password hash is atomically moved to the normal path.
- Settlement (on leaving the ``async with``): this attempt's own entries are released if a session
  was issued or verification never started; otherwise they are kept for the window.

Registration::

    async with admission.registration(email=..., client=...) as attempt:
        password_hash = await attempt.hash_password(password)
        ...insert user, workspace and session in one transaction...

Registration entries are kept once hashing has started and released only if it never started.
(Phase 2.2 interface; since Phase 2.3 option B the register endpoint takes no password and uses
:meth:`AuthAdmission.admit_email_request` instead, see below.)

Phase 2.3 (ADR-0010):

- :meth:`AuthAdmission.admit_email_request` (register, resend-verification): reserves the
  per-address, per-IP and shared ``mail:email`` rules and **never releases them**: every request
  counts, whatever the address's state, so the limits reveal nothing about accounts.
- :meth:`AuthAdmission.verification` (verify-email): reserves ``verify:ip`` for every request;
  the new password is hashed only inside the block, with the new-password slot share.
- :meth:`AuthAdmission.password_change`: ``password:user`` counts failed attempts. Entries are
  released when the change succeeds or verification of the current password never started.
  There is no IP rule (P18), so it needs no reliable client IP.

The types enforce the order: only :meth:`AuthAdmission.login` creates a :class:`LoginAttempt`,
only :meth:`LoginAttempt.confirm` creates a :class:`ConfirmedLogin`, and only that can verify.
"""

import asyncio
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from types import TracebackType
from typing import Self

from visioniq.core.config import Environment, Settings
from visioniq.core.errors import DeploymentLimitError, RateLimitedError, ServiceUnavailableError
from visioniq.core.logging import get_logger
from visioniq.core.security.client_address import (
    ClientAddress,
    ClientIpUnavailable,
    IpPolicy,
    ReasonLogThrottle,
    ip_policy,
)
from visioniq.core.security.device_cookies import (
    DeviceTokenClaims,
    device_token_confirms,
    issue_device_token,
    read_device_token,
)
from visioniq.core.security.keys import SecurityKeys
from visioniq.core.security.passwords import PasswordHasher, StartMarker
from visioniq.core.security.rate_limit import (
    RateLimitKey,
    RateLimitKeys,
    RateLimitRule,
    RedisRateLimiter,
    Reservation,
)
from visioniq.modules.identity.models import User, normalize_email

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class LoginRules:
    email_ip: RateLimitRule
    email: RateLimitRule
    ip: RateLimitRule
    email_device: RateLimitRule
    ip_device: RateLimitRule

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        return cls(
            email_ip=RateLimitRule("login:email_ip", settings.rate_limit_login_email_ip),
            email=RateLimitRule("login:email", settings.rate_limit_login_email),
            ip=RateLimitRule("login:ip", settings.rate_limit_login_ip),
            email_device=RateLimitRule(
                "login:email_device", settings.rate_limit_login_email_device
            ),
            ip_device=RateLimitRule("login:ip_device", settings.rate_limit_login_ip_device),
        )


@dataclass(frozen=True, slots=True)
class RegistrationRules:
    email: RateLimitRule
    ip: RateLimitRule
    deployment: RateLimitRule | None = None  # every registration request, all clients together

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        spec = settings.rate_limit_register_deployment
        return cls(
            email=RateLimitRule("register:email", settings.rate_limit_register_email),
            ip=RateLimitRule("register:ip", settings.rate_limit_register_ip),
            deployment=RateLimitRule("register:deployment", spec) if spec else None,
        )


@dataclass(frozen=True, slots=True)
class VerificationRules:
    """Phase 2.3 rules (P5). ``register:*`` stay in :class:`RegistrationRules`."""

    resend_email: RateLimitRule
    resend_ip: RateLimitRule
    mail_email: RateLimitRule
    verify_ip: RateLimitRule
    password_user: RateLimitRule
    mail_deployment: RateLimitRule | None = None  # every email request, all clients together

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        spec = settings.rate_limit_mail_deployment
        return cls(
            mail_deployment=RateLimitRule("mail:deployment", spec) if spec else None,
            resend_email=RateLimitRule("resend:email", settings.rate_limit_resend_email),
            resend_ip=RateLimitRule("resend:ip", settings.rate_limit_resend_ip),
            mail_email=RateLimitRule("mail:email", settings.rate_limit_mail_email),
            verify_ip=RateLimitRule("verify:ip", settings.rate_limit_verify_ip),
            password_user=RateLimitRule("password:user", settings.rate_limit_password_user),
        )


class EmailRequestKind(StrEnum):
    REGISTER = "register"
    RESEND = "resend"


@dataclass(frozen=True, slots=True)
class UserCredentials:
    id: uuid.UUID
    password_hash: str = field(repr=False)
    is_active: bool
    email_verified: bool

    @classmethod
    def of(cls, user: User) -> Self:
        return cls(
            id=user.id,
            password_hash=user.password_hash,
            is_active=user.is_active,
            email_verified=user.email_verified_at is not None,
        )


class LoginPath(StrEnum):
    NORMAL = "normal"
    DEVICE = "device"


class LoginOutcome(StrEnum):
    VERIFIED = "verified"  # the caller creates a session, then calls session_issued()
    WRONG_PASSWORD = "wrong_password"  # noqa: S105 - outcome label, not a password
    UNKNOWN_EMAIL = "unknown_email"
    INACTIVE_ACCOUNT = "inactive_account"
    UNVERIFIED_ACCOUNT = "unverified_account"


@dataclass(frozen=True, slots=True)
class LoginVerification:
    outcome: LoginOutcome
    needs_rehash: bool = False


def should_release_login(*, session_issued: bool, verification_started: bool) -> bool:
    """Login entries count failed guesses: released only when a session was issued or no
    password verification ever ran (e.g. hashing-queue timeout)."""
    return session_issued or not verification_started


def should_release_registration(*, hashing_started: bool) -> bool:
    """Registration entries count completed sign-up attempts (including successes and duplicate
    emails): released only when hashing never started."""
    return not hashing_started


_SETTLED_MESSAGE = "the attempt is already settled; use it only inside its 'async with' block"


@dataclass(slots=True)
class _LoginState:
    reservation: Reservation | None
    # Set by the password hasher itself once verification work was submitted (never by a
    # callback), so a submitted attempt is never settled as "not started".
    verification: StartMarker = field(default_factory=StartMarker)
    session_issued: bool = False
    # Set when the guard exits. Afterwards no stage may run: a verification outside the block
    # would be a password guess with no rate-limit reservation behind it.
    settled: bool = False

    def require_open(self) -> None:
        if self.settled:
            raise RuntimeError(_SETTLED_MESSAGE)


class AuthAdmission:
    def __init__(
        self,
        *,
        environment: Environment,
        login_rules: LoginRules,
        registration_rules: RegistrationRules,
        verification_rules: VerificationRules,
        limiter: RedisRateLimiter,
        rate_limit_keys: RateLimitKeys,
        security_keys: SecurityKeys,
        hasher: PasswordHasher,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        log_throttle: ReasonLogThrottle | None = None,
    ) -> None:
        self._environment = environment
        self._login_rules = login_rules
        self._registration_rules = registration_rules
        self._verification_rules = verification_rules
        self._limiter = limiter
        self._keys = rate_limit_keys
        self._security_keys = security_keys
        if not hasher.is_ready:
            # Otherwise the first unknown-email login would pay for the dummy hash (timing leak).
            raise ValueError("start the password hasher (await hasher.start()) before admission")
        self._hasher = hasher
        self._clock = clock
        self._throttle = log_throttle or ReasonLogThrottle()

    def login(
        self, *, email: str, client: ClientAddress, device_token: str | None
    ) -> "_LoginGuard":
        return _LoginGuard(self, normalize_email(email), client, device_token)

    def registration(self, *, email: str, client: ClientAddress) -> "_RegistrationGuard":
        return _RegistrationGuard(self, normalize_email(email), client)

    async def admit_email_request(
        self, kind: EmailRequestKind, *, email: str, client: ClientAddress
    ) -> None:
        """Count one register or resend request against its address, its IP (when known) and
        the shared ``mail:email`` rule, all or nothing. The entries are never released.

        Then, when configured, against the deployment-wide rules (``mail:deployment``, and
        ``register:deployment`` for registrations). They count only requests the rules above
        accepted, so a client blocked there never uses the deployment's allowance; when they
        refuse, the entries above are released and :class:`DeploymentLimitError` is raised."""
        ip = self._admit_client(client)  # production: rejects before any I/O
        email = normalize_email(email)
        if kind is EmailRequestKind.REGISTER:
            email_rule, ip_rule = self._registration_rules.email, self._registration_rules.ip
        else:
            email_rule = self._verification_rules.resend_email
            ip_rule = self._verification_rules.resend_ip
        path = [
            self._keys.key(email_rule, email),
            self._keys.key(self._verification_rules.mail_email, email),
        ]
        if ip is not None:
            path.append(self._keys.key(ip_rule, ip))
        reservation = await self._limiter.reserve(path)
        shared = [self._verification_rules.mail_deployment]
        if kind is EmailRequestKind.REGISTER:
            shared.append(self._registration_rules.deployment)
        deployment = [self._keys.deployment(rule) for rule in shared if rule is not None]
        if deployment:
            try:
                await self._limiter.reserve(deployment)
            except RateLimitedError as exc:
                await self._limiter.release(reservation)
                raise DeploymentLimitError(exc.retry_after_ms) from None

    def verification(self, *, client: ClientAddress) -> "_VerificationGuard":
        return _VerificationGuard(self, client)

    def password_change(self, *, user_id: uuid.UUID) -> "_PasswordChangeGuard":
        return _PasswordChangeGuard(self, user_id)

    def issue_device_token(self, *, email: str, user: UserCredentials) -> str:
        return issue_device_token(
            self._security_keys,
            email=normalize_email(email),
            user_id=user.id,
            password_hash=user.password_hash,
            now=self._clock(),
        )

    # ── internals shared by the guards ─────────────────────────

    def _admit_client(self, client: ClientAddress) -> str | None:
        """The IP identity for rate-limit keys, None to skip IP rules, or raise (production)."""
        policy = ip_policy(self._environment, client)
        if policy is IpPolicy.WITH_IP:
            return client.rate_limit_identity
        reason = client.unavailable_reason or ClientIpUnavailable.PEER_UNAVAILABLE
        suppressed = self._throttle.check(reason.value)
        if policy is IpPolicy.REJECT:
            if suppressed is not None:
                logger.error(
                    "client_ip_unavailable",
                    reason=reason.value,
                    action="rejected",
                    suppressed=suppressed,
                )
            raise ServiceUnavailableError
        # Development/test. "no_trusted_proxy" is announced once at startup instead.
        if suppressed is not None and reason is not ClientIpUnavailable.NO_TRUSTED_PROXY:
            logger.warning(
                "client_ip_unavailable",
                reason=reason.value,
                action="ip_limits_skipped",
                suppressed=suppressed,
            )
        return None

    def _normal_path(self, email: str, ip: str | None) -> list[RateLimitKey]:
        rules = self._login_rules
        path = [self._keys.key(rules.email, email)]
        if ip is not None:
            path += [self._keys.key(rules.email_ip, email, ip), self._keys.key(rules.ip, ip)]
        return path

    def _device_path(self, email: str, ip: str | None) -> list[RateLimitKey]:
        rules = self._login_rules
        path = [self._keys.key(rules.email_device, email)]
        if ip is not None:
            path.append(self._keys.key(rules.ip_device, ip))
        return path

    def _registration_path(self, email: str, ip: str | None) -> list[RateLimitKey]:
        rules = self._registration_rules
        path = [self._keys.key(rules.email, email)]
        if ip is not None:
            path.append(self._keys.key(rules.ip, ip))
        return path

    async def _release(self, reservation: Reservation | None) -> None:
        if reservation is not None:
            # shield: a second cancellation must not interrupt the release.
            await asyncio.shield(self._limiter.release(reservation))


class ConfirmedLogin:
    """Stage-2-confirmed attempt. Only this object can run password verification."""

    def __init__(
        self, admission: AuthAdmission, state: _LoginState, user: UserCredentials | None
    ) -> None:
        self._admission = admission
        self._state = state
        self._user = user
        self._verification_requested = False
        self._outcome: LoginOutcome | None = None  # set only when verification completes

    async def verify(self, password: str) -> LoginVerification:
        self._state.require_open()
        if self._verification_requested:
            raise RuntimeError("an attempt verifies a password once")
        self._verification_requested = True
        result = await self._verify(password)
        self._outcome = result.outcome
        return result

    async def _verify(self, password: str) -> LoginVerification:
        hasher = self._admission._hasher
        marker = self._state.verification

        if self._user is None:
            await hasher.verify_dummy(password, marker=marker)
            return LoginVerification(LoginOutcome.UNKNOWN_EMAIL)
        if not await hasher.verify(self._user.password_hash, password, marker=marker):
            return LoginVerification(LoginOutcome.WRONG_PASSWORD)
        # Account state is checked only after the password, so these cases cost the same as a
        # wrong password and all of them end in the same generic error.
        if not self._user.is_active:
            return LoginVerification(LoginOutcome.INACTIVE_ACCOUNT)
        if not self._user.email_verified:
            return LoginVerification(LoginOutcome.UNVERIFIED_ACCOUNT)
        return LoginVerification(
            LoginOutcome.VERIFIED, needs_rehash=hasher.needs_rehash(self._user.password_hash)
        )

    def session_issued(self) -> None:
        """Record that a session was created, which releases this attempt's entries at
        settlement. Only valid once, after a VERIFIED outcome, inside the ``async with`` block:
        a failed attempt (wrong password, unknown email, inactive account) can never be released
        this way."""
        self._state.require_open()
        if self._outcome is not LoginOutcome.VERIFIED:
            raise RuntimeError("a session can only follow a verified password")
        if self._state.session_issued:
            raise RuntimeError("a session is issued once per attempt")
        self._state.session_issued = True


class LoginAttempt:
    """Stage-1-admitted attempt. Only this object can be confirmed after the user lookup."""

    def __init__(
        self,
        admission: AuthAdmission,
        state: _LoginState,
        *,
        path: LoginPath,
        claims: DeviceTokenClaims | None,
        normal_path: list[RateLimitKey],
    ) -> None:
        self._admission = admission
        self._state = state
        self.path = path
        self._claims = claims
        self._normal_path = normal_path
        self._confirmed = False

    async def confirm(self, user: UserCredentials | None) -> ConfirmedLogin:
        self._state.require_open()
        if self._confirmed:
            raise RuntimeError("an attempt is confirmed once")
        self._confirmed = True
        if self.path is LoginPath.DEVICE and not (
            user is not None
            and self._claims is not None
            and device_token_confirms(
                self._admission._security_keys,
                self._claims,
                user_id=user.id,
                password_hash=user.password_hash,
            )
        ):
            current = self._state.reservation
            if current is None:  # pragma: no cover - a guard always holds a reservation here
                raise RuntimeError("no reservation to reroute")
            try:
                self._state.reservation = await self._admission._limiter.reroute(
                    current, self._normal_path
                )
            except RateLimitedError:
                self._state.reservation = None  # the script already left the device path
                raise
            self.path = LoginPath.NORMAL
        return ConfirmedLogin(self._admission, self._state, user)


class _LoginGuard:
    def __init__(
        self, admission: AuthAdmission, email: str, client: ClientAddress, device_token: str | None
    ) -> None:
        self._admission = admission
        self._email = email
        self._client = client
        self._device_token = device_token
        self._state: _LoginState | None = None

    async def __aenter__(self) -> LoginAttempt:
        admission = self._admission
        ip = admission._admit_client(self._client)  # production: rejects before any I/O
        claims = read_device_token(
            admission._security_keys, self._device_token, email=self._email, now=admission._clock()
        )
        normal = admission._normal_path(self._email, ip)
        if claims is not None:
            reservation = await admission._limiter.reserve(
                admission._device_path(self._email, ip), normal
            )
            path = LoginPath.NORMAL if reservation.used_fallback else LoginPath.DEVICE
        else:
            reservation = await admission._limiter.reserve(normal)
            path = LoginPath.NORMAL
        self._state = _LoginState(reservation)
        return LoginAttempt(admission, self._state, path=path, claims=claims, normal_path=normal)

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        state = self._state
        if state is None:  # pragma: no cover - __aenter__ raised, nothing reserved
            return
        state.settled = True  # from now on every stage refuses to run
        if should_release_login(
            session_issued=state.session_issued, verification_started=state.verification.started
        ):
            await self._admission._release(state.reservation)


class RegistrationAttempt:
    def __init__(self, admission: AuthAdmission) -> None:
        self._admission = admission
        self._hashing = StartMarker()  # set by the hasher once hashing work was submitted
        self._settled = False

    @property
    def hashing_started(self) -> bool:
        return self._hashing.started

    async def hash_password(self, password: str) -> str:
        if self._settled:  # hashing outside the block would bypass the registration limits
            raise RuntimeError(_SETTLED_MESSAGE)
        return await self._admission._hasher.hash(password, marker=self._hashing)


class _RegistrationGuard:
    def __init__(self, admission: AuthAdmission, email: str, client: ClientAddress) -> None:
        self._admission = admission
        self._email = email
        self._client = client
        self._reservation: Reservation | None = None
        self._attempt: RegistrationAttempt | None = None

    async def __aenter__(self) -> RegistrationAttempt:
        admission = self._admission
        ip = admission._admit_client(self._client)
        self._reservation = await admission._limiter.reserve(
            admission._registration_path(self._email, ip)
        )
        self._attempt = RegistrationAttempt(admission)
        return self._attempt

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._attempt is None:  # pragma: no cover - __aenter__ raised, nothing reserved
            return
        self._attempt._settled = True
        if should_release_registration(hashing_started=self._attempt.hashing_started):
            await self._admission._release(self._reservation)


class VerificationAttempt:
    """One verify-email request. The new password may be hashed only inside the block."""

    def __init__(self, admission: AuthAdmission) -> None:
        self._admission = admission
        self._settled = False

    async def hash_password(self, password: str) -> str:
        if self._settled:
            raise RuntimeError(_SETTLED_MESSAGE)
        return await self._admission._hasher.hash(password)


class _VerificationGuard:
    def __init__(self, admission: AuthAdmission, client: ClientAddress) -> None:
        self._admission = admission
        self._client = client
        self._attempt: VerificationAttempt | None = None

    async def __aenter__(self) -> VerificationAttempt:
        admission = self._admission
        ip = admission._admit_client(self._client)
        if ip is not None:
            # Every request counts (never released): token guessing is bounded per IP.
            await admission._limiter.reserve(
                [admission._keys.key(admission._verification_rules.verify_ip, ip)]
            )
        self._attempt = VerificationAttempt(admission)
        return self._attempt

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._attempt is not None:
            self._attempt._settled = True


class PasswordChangeAttempt:
    """Verify the current password, then hash the new one; :meth:`succeeded` after the commit."""

    def __init__(self, admission: AuthAdmission) -> None:
        self._admission = admission
        self._verification = StartMarker()  # set by the hasher once verification was submitted
        self._verified = False
        self._succeeded = False
        self._settled = False

    def _require_open(self) -> None:
        if self._settled:
            raise RuntimeError(_SETTLED_MESSAGE)

    async def verify_current(self, password_hash: str, password: str) -> bool:
        self._require_open()
        if self._verification.started:
            raise RuntimeError("an attempt verifies the current password once")
        self._verified = await self._admission._hasher.verify(
            password_hash, password, marker=self._verification
        )
        return self._verified

    async def hash_new(self, password: str) -> str:
        self._require_open()
        if not self._verified:
            raise RuntimeError("the current password must be verified first")
        return await self._admission._hasher.hash(password)

    def succeeded(self) -> None:
        self._require_open()
        if not self._verified:
            raise RuntimeError("only a verified attempt can succeed")
        self._succeeded = True


class _PasswordChangeGuard:
    def __init__(self, admission: AuthAdmission, user_id: uuid.UUID) -> None:
        self._admission = admission
        self._user_id = user_id
        self._reservation: Reservation | None = None
        self._attempt: PasswordChangeAttempt | None = None

    async def __aenter__(self) -> PasswordChangeAttempt:
        admission = self._admission
        rule = admission._verification_rules.password_user
        self._reservation = await admission._limiter.reserve(
            [admission._keys.key(rule, str(self._user_id))]
        )
        self._attempt = PasswordChangeAttempt(admission)
        return self._attempt

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        attempt = self._attempt
        if attempt is None:  # pragma: no cover - __aenter__ raised, nothing reserved
            return
        attempt._settled = True
        # Like login: count failed guesses of the current password only.
        if attempt._succeeded or not attempt._verification.started:
            await self._admission._release(self._reservation)
