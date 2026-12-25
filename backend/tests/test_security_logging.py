"""Nothing sensitive reaches the logs: rendered output is checked, not just event dicts."""

from ipaddress import IPv4Address
from pathlib import Path
from typing import Literal

import pytest
from fastapi import FastAPI
from redis.asyncio import Redis
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from tests.admission_support import build_env, make_user
from tests.conftest import (
    ALLOWED_ORIGIN,
    JSON_LOGGING,
    LogReader,
    make_production_settings,
    make_settings,
    running_client,
)
from visioniq.core.config import Environment
from visioniq.core.errors import RateLimitedError, ServiceUnavailableError
from visioniq.core.logging import REDACTED, configure_logging, get_logger, redact_sensitive
from visioniq.core.security.client_address import ClientAddress, ClientIpUnavailable
from visioniq.core.security.csrf import issue_csrf_token
from visioniq.core.security.keys import SecurityKeys
from visioniq.core.security.session_tokens import generate_session_token
from visioniq.main import create_app
from visioniq.modules.identity.admission import LoginOutcome
from visioniq.modules.identity.models import User

SENTINEL_PASSWORD = "Sentinel-Password-#42"
SENTINEL_EMAIL = "sentinel.person@example.test"
SENTINEL_IP = "203.0.113.201"
SENTINEL_HASH = "$argon2id$v=19$m=65536,t=3,p=4$U0VOVElORUxTQUxU$U0VOVElORUxIQVNIVkFMVUU"


def _raise_with_secret_locals() -> None:
    password = SENTINEL_PASSWORD  # a local a careless traceback renderer would print
    token = "sentinel-token-value"
    raise ValueError(f"failed for {len(password) + len(token)} characters")


@pytest.mark.parametrize("log_format", ["json", "console"])
def test_tracebacks_never_include_local_variables(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], log_format: Literal["json", "console"]
) -> None:
    configure_logging(make_settings(tmp_path, log_format=log_format, log_level="INFO"))
    try:
        _raise_with_secret_locals()
    except ValueError:
        get_logger("visioniq.test").exception("operation_failed")

    output = capsys.readouterr().out
    assert "operation_failed" in output
    assert "_raise_with_secret_locals" in output  # the traceback itself is still there
    assert SENTINEL_PASSWORD not in output
    assert "sentinel-token-value" not in output


def test_csrf_keys_are_redacted() -> None:
    event = {"event": "x", "csrf": "abc", "csrf_token": "def", "X-CSRF-Token": "ghi"}

    result = redact_sensitive(None, "info", event)

    assert result["csrf"] == result["csrf_token"] == result["X-CSRF-Token"] == REDACTED


async def _duplicate_user_error(db_session: AsyncSession) -> IntegrityError:
    db_session.add(User(email=SENTINEL_EMAIL, password_hash=SENTINEL_HASH, display_name="A"))
    await db_session.flush()
    db_session.add(User(email=SENTINEL_EMAIL, password_hash=SENTINEL_HASH, display_name="B"))
    with pytest.raises(IntegrityError) as error:
        await db_session.flush()
    await db_session.rollback()
    return error.value


@pytest.mark.integration
async def test_database_exception_text_hides_parameters_but_postgres_quotes_the_key(
    db_session: AsyncSession,
) -> None:
    error = await _duplicate_user_error(db_session)

    assert SENTINEL_HASH not in str(error)  # hide_parameters=True
    assert "SQL parameters hidden" in str(error)
    # PostgreSQL's own DETAIL still quotes the conflicting value, so logs must sanitise it.
    assert SENTINEL_EMAIL in str(error.orig)


@pytest.mark.integration
@pytest.mark.parametrize("log_format", ["json", "console"])
async def test_logged_database_errors_keep_only_sqlstate_and_names(
    db_session: AsyncSession,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    log_format: Literal["json", "console"],
) -> None:
    error = await _duplicate_user_error(db_session)
    configure_logging(make_settings(tmp_path, log_format=log_format, log_level="INFO"))

    get_logger("visioniq.test").error("registration_failed", exc_info=error)

    output = capsys.readouterr().out
    assert "SanitizedDatabaseError" in output
    assert "sqlstate=23505" in output
    assert "constraint_name=uq_users_email" in output
    assert SENTINEL_EMAIL not in output
    assert "sentinel.person" not in output
    assert SENTINEL_HASH not in output


@pytest.mark.integration
async def test_unhandled_database_error_in_a_request_is_logged_sanitised(
    db_session: AsyncSession, tmp_path: Path, json_logs: LogReader
) -> None:
    error = await _duplicate_user_error(db_session)
    app: FastAPI = create_app(make_settings(tmp_path, **JSON_LOGGING))

    async def failing() -> None:
        raise error

    app.add_api_route("/api/v1/_test/fail", failing)
    async with running_client(app) as client:
        response = await client.get("/api/v1/_test/fail")

    logs = json_logs()
    assert response.status_code == 500
    assert SENTINEL_EMAIL not in response.text
    unhandled = [e for e in logs if e["event"] == "unhandled_exception"]
    assert len(unhandled) == 1
    assert "sqlstate=23505" in str(unhandled[0])
    assert SENTINEL_EMAIL not in str(logs)
    assert SENTINEL_HASH not in str(logs)


@pytest.mark.integration
async def test_security_flows_never_log_credentials_or_identifiers(
    tmp_path: Path, redis_client: Redis, redis_namespace: str, json_logs: LogReader
) -> None:
    settings = make_settings(tmp_path, **JSON_LOGGING)
    keys = SecurityKeys.from_settings(settings)
    session = generate_session_token()
    csrf = issue_csrf_token(keys.csrf, session.token_hash)

    # CSRF rejection with a real session cookie and a wrong token.
    app = create_app(settings)

    async def change() -> dict[str, bool]:
        return {"ok": True}

    app.add_api_route("/api/v1/_test/change", change, methods=["POST"])
    # A well-formed token with a wrong MAC. Replacing the *last* character is not enough (the
    # cause of this test's intermittent failure, security review F12): it carries only 4 bits,
    # so 1 time in 16 it already was "A" and the "wrong" token was the valid one. The first
    # character carries 6 bits, so any other value is a different, well-formed MAC.
    prefix, mac = csrf.rsplit(".", 1)
    wrong_csrf = f"{prefix}.{'B' if mac[0] == 'A' else 'A'}{mac[1:]}"
    assert wrong_csrf != csrf
    async with running_client(app) as client:
        rejected = await client.post(
            "/api/v1/_test/change",
            headers={
                "Origin": ALLOWED_ORIGIN,
                "Cookie": f"viq_session={session.cookie_value}; viq_csrf={csrf}",
                "X-CSRF-Token": wrong_csrf,
            },
        )
    assert rejected.status_code == 403

    # Login: failures until rate limited, a device token, a success; then a production rejection.
    env = await build_env(redis_client, redis_namespace)
    user = make_user(SENTINEL_PASSWORD)
    device_token = env.admission.issue_device_token(email=SENTINEL_EMAIL, user=user)
    client_address = ClientAddress(IPv4Address(SENTINEL_IP))
    for _ in range(6):
        try:
            async with env.admission.login(
                email=SENTINEL_EMAIL, client=client_address, device_token=None
            ) as attempt:
                await (await attempt.confirm(user)).verify("wrong " + SENTINEL_PASSWORD)
        except RateLimitedError:
            pass
    async with env.admission.login(
        email=SENTINEL_EMAIL, client=client_address, device_token=device_token
    ) as attempt:
        confirmed = await attempt.confirm(user)
        assert (await confirmed.verify(SENTINEL_PASSWORD)).outcome is LoginOutcome.VERIFIED
        confirmed.session_issued()
    production = await build_env(
        redis_client,
        redis_namespace,
        environment=Environment.PRODUCTION,
        settings=make_production_settings(tmp_path),
    )
    with pytest.raises(ServiceUnavailableError):
        async with production.admission.login(
            email=SENTINEL_EMAIL,
            client=ClientAddress(None, ClientIpUnavailable.BYPASSED_PROXY),
            device_token=device_token,
        ):
            pass
    async with env.admission.registration(email=SENTINEL_EMAIL, client=client_address) as reg:
        await reg.hash_password(SENTINEL_PASSWORD)
    env.hasher.close()
    production.hasher.close()

    output = str(json_logs())
    events = output
    assert "rate_limited" in events
    assert "csrf_rejected" in events
    assert "client_ip_unavailable" in events
    for secret in (
        SENTINEL_PASSWORD,
        SENTINEL_EMAIL,
        "sentinel.person",
        SENTINEL_IP,
        session.cookie_value,
        session.token_hash.hex(),
        csrf,
        device_token,
        user.password_hash,
    ):
        assert secret not in output, secret
