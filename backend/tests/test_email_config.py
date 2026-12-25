"""Settings for verification email: links, senders and SMTP transport security."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.conftest import (
    make_notifier_production_settings,
    make_notifier_settings,
    make_production_settings,
    make_settings,
)
from visioniq.core.config import (
    Environment,
    NotifierSettings,
    RateLimitSpec,
    is_reserved_sender_domain,
)


def test_production_email_settings_are_accepted(tmp_path: Path) -> None:
    settings = make_notifier_production_settings(tmp_path)
    assert settings.public_app_url == "https://app.example.test"
    assert settings.email_backend == "smtp"
    assert settings.smtp_security == "starttls"


# ── Sender address (security review F11) ──────────────────────


def test_the_default_sender_is_a_placeholder_on_a_reserved_domain() -> None:
    default = NotifierSettings.model_fields["email_from"].default
    assert default == "VisionIQ <no-reply@visioniq.example.com>"
    assert is_reserved_sender_domain("no-reply@visioniq.example.com")


@pytest.mark.parametrize(
    "address",
    [
        "no-reply@example.com",
        "no-reply@EXAMPLE.ORG",
        "no-reply@mail.example.net",
        "no-reply@visioniq.example.com.",  # trailing dot (fully qualified form)
        "no-reply@visioniq.example",
        "no-reply@visioniq.test",
        "no-reply@host.invalid",
        "no-reply@localhost",
        "no-reply@mail.localhost",
        "no-reply@printer.local",
        "no-reply@mailhost",  # a single label is not a public domain
    ],
)
def test_reserved_sender_domains(address: str) -> None:
    assert is_reserved_sender_domain(address)


@pytest.mark.parametrize(
    "address",
    [
        "no-reply@notify.visioniq-selfhosted.net",
        "no-reply@examples.com",  # only the exact reserved names, not look-alikes
        "no-reply@myexample.com",
        "no-reply@example.co.uk",
        "no-reply@test.com",
        "no-reply@mail.testing.org",
    ],
)
def test_ordinary_sender_domains(address: str) -> None:
    assert not is_reserved_sender_domain(address)


@pytest.mark.parametrize(
    "email_from",
    [
        "VisionIQ <no-reply@visioniq.example.com>",
        "no-reply@example.org",
        "Mailer <mailer@staging.test>",
        "mailer@localhost",
    ],
)
def test_production_refuses_a_reserved_sender_domain(tmp_path: Path, email_from: str) -> None:
    with pytest.raises(ValidationError, match="VISIONIQ_EMAIL_FROM must be an address on your own"):
        make_notifier_production_settings(tmp_path, email_from=email_from)


def test_production_refuses_the_default_sender(tmp_path: Path) -> None:
    overrides = {
        "environment": Environment.PRODUCTION,
        "public_app_url": "https://app.example.test",
    }
    with pytest.raises(ValidationError, match="VISIONIQ_EMAIL_FROM must be an address on your own"):
        make_notifier_settings(
            tmp_path, email_backend="smtp", smtp_host="smtp.example.test", **overrides
        )


def test_the_placeholder_sender_is_allowed_outside_production(tmp_path: Path) -> None:
    for environment in (Environment.DEVELOPMENT, Environment.TEST):
        settings = make_notifier_settings(tmp_path, environment=environment)
        assert settings.email_from == "VisionIQ <no-reply@visioniq.example.com>"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("http://localhost:3000", "http://localhost:3000"),
        ("http://localhost:3000/", "http://localhost:3000"),
        ("https://app.example.com", "https://app.example.com"),
        ("  https://app.example.com/  ", "https://app.example.com"),
    ],
)
def test_public_app_url_is_normalised_to_an_origin(
    tmp_path: Path, value: str, expected: str
) -> None:
    assert make_settings(tmp_path, public_app_url=value).public_app_url == expected


@pytest.mark.parametrize(
    "value",
    [
        "app.example.com",
        "ftp://app.example.com",
        "javascript:alert(1)",
        "https://",
        "https://app.example.com/verify",
        "https://app.example.com?next=evil",
        "https://app.example.com#token",
        "https://user@app.example.com",
        "https://evil.example@app.example.com",
    ],
)
def test_public_app_url_must_be_a_bare_http_origin(tmp_path: Path, value: str) -> None:
    with pytest.raises(ValidationError, match="VISIONIQ_PUBLIC_APP_URL"):
        make_settings(tmp_path, public_app_url=value)


def test_production_requires_an_https_public_app_url(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="VISIONIQ_PUBLIC_APP_URL must be an https"):
        make_notifier_production_settings(tmp_path, public_app_url="http://app.example.test")


def test_production_refuses_the_development_file_sender(tmp_path: Path) -> None:
    # The memory sender is refused outside tests by a separate rule (tested below).
    with pytest.raises(ValidationError, match="VISIONIQ_EMAIL_BACKEND must be smtp"):
        make_notifier_production_settings(tmp_path, email_backend="file")


def test_production_requires_an_smtp_host(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="VISIONIQ_SMTP_HOST is required"):
        make_notifier_production_settings(tmp_path, smtp_host="")


def test_production_refuses_unencrypted_smtp(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="VISIONIQ_SMTP_SECURITY must be starttls or ssl"):
        make_notifier_production_settings(tmp_path, smtp_security="none")


@pytest.mark.parametrize("security", ["starttls", "ssl"])
def test_production_accepts_encrypted_smtp(tmp_path: Path, security: str) -> None:
    assert (
        make_notifier_production_settings(tmp_path, smtp_security=security).smtp_security
        == security
    )


def test_unencrypted_smtp_is_allowed_outside_production(tmp_path: Path) -> None:
    # Local SMTP sinks such as Mailpit listen without TLS.
    settings = make_settings(
        tmp_path, environment=Environment.DEVELOPMENT, email_backend="smtp", smtp_security="none"
    )
    assert settings.smtp_security == "none"


def test_memory_backend_is_refused_in_development(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="VISIONIQ_EMAIL_BACKEND=memory"):
        make_settings(tmp_path, environment=Environment.DEVELOPMENT, email_backend="memory")


def test_memory_backend_is_refused_in_production(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="VISIONIQ_EMAIL_BACKEND=memory"):
        make_production_settings(tmp_path, email_backend="memory")


def test_memory_backend_is_allowed_in_tests(tmp_path: Path) -> None:
    assert make_settings(tmp_path, email_backend="memory").email_backend == "memory"


def test_file_backend_is_allowed_in_development(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, environment=Environment.DEVELOPMENT, email_backend="file")
    assert settings.email_backend == "file"


@pytest.mark.parametrize("environment", [Environment.DEVELOPMENT, Environment.TEST])
@pytest.mark.parametrize(
    "credentials",
    [
        {"smtp_username": "mailer"},
        {"smtp_password": "secret"},
        {"smtp_username": "m", "smtp_password": "s"},
    ],
)
def test_smtp_credentials_are_refused_without_tls_in_every_environment(
    tmp_path: Path, environment: Environment, credentials: dict[str, str]
) -> None:
    """B6: with security "none" the client would send AUTH PLAIN in the clear, so credentials
    are refused in every environment, for every process (not only in production)."""
    for factory in (make_settings, make_notifier_settings):
        with pytest.raises(ValidationError, match="only sent over TLS"):
            factory(
                tmp_path,
                environment=environment,
                email_backend="smtp",
                smtp_host="smtp.example.test",
                smtp_security="none",
                **credentials,
            )


@pytest.mark.parametrize("security", ["starttls", "ssl"])
def test_smtp_credentials_are_accepted_over_tls(tmp_path: Path, security: str) -> None:
    settings = make_notifier_settings(
        tmp_path,
        environment=Environment.DEVELOPMENT,
        email_backend="smtp",
        smtp_host="smtp.example.test",
        smtp_security=security,
        smtp_username="mailer",
        smtp_password="secret",
    )
    assert settings.smtp_username == "mailer"


def test_an_empty_smtp_password_is_not_a_credential(tmp_path: Path) -> None:
    # Compose passes unset variables as empty strings (VISIONIQ_SMTP_PASSWORD: "").
    settings = make_notifier_settings(
        tmp_path,
        environment=Environment.DEVELOPMENT,
        email_backend="smtp",
        smtp_host="mailpit",
        smtp_security="none",
        smtp_username="",
        smtp_password="",
    )
    assert settings.smtp_security == "none"


@pytest.mark.parametrize("environment", [Environment.DEVELOPMENT, Environment.TEST])
@pytest.mark.parametrize("host", ["", "   "])
def test_the_notifier_needs_an_smtp_host_for_the_smtp_backend(
    tmp_path: Path, environment: Environment, host: str
) -> None:
    """B6: the default Compose stack has no SMTP sink. A notifier told to use SMTP without a host
    refuses to start, in every environment, instead of failing every email silently."""
    with pytest.raises(ValidationError, match="VISIONIQ_SMTP_HOST is required"):
        make_notifier_settings(
            tmp_path, environment=environment, email_backend="smtp", smtp_host=host
        )


def test_other_backends_and_processes_need_no_smtp_host(tmp_path: Path) -> None:
    assert make_notifier_settings(tmp_path, email_backend="file").smtp_host == ""
    # The API does not send email: its settings never require a host.
    assert make_settings(tmp_path, email_backend="smtp", smtp_host="").smtp_host == ""


def test_smtp_password_is_secret(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, smtp_password="smtp-sentinel-password")
    assert "smtp-sentinel-password" not in repr(settings)
    assert "smtp-sentinel-password" not in settings.model_dump_json()


@pytest.mark.parametrize("port", [0, 65_536])
def test_smtp_port_must_be_valid(tmp_path: Path, port: int) -> None:
    with pytest.raises(ValidationError):
        make_settings(tmp_path, smtp_port=port)


def test_email_rate_limit_defaults_match_the_approved_values(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    assert settings.rate_limit_register_email == RateLimitSpec(limit=3, window_s=3600)
    assert settings.rate_limit_register_ip == RateLimitSpec(limit=20, window_s=3600)
    assert settings.rate_limit_resend_email == RateLimitSpec(limit=3, window_s=3600)
    assert settings.rate_limit_resend_ip == RateLimitSpec(limit=10, window_s=3600)
    assert settings.rate_limit_mail_email == RateLimitSpec(limit=5, window_s=86_400)
    assert settings.rate_limit_verify_ip == RateLimitSpec(limit=20, window_s=900)
    assert settings.rate_limit_password_user == RateLimitSpec(limit=5, window_s=900)


def test_email_rate_limits_parse_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VISIONIQ_RATE_LIMIT_MAIL_EMAIL", "2/86400")
    monkeypatch.setenv("VISIONIQ_RATE_LIMIT_PASSWORD_USER", "3/600")
    settings = make_settings(tmp_path)
    assert settings.rate_limit_mail_email == RateLimitSpec(limit=2, window_s=86_400)
    assert settings.rate_limit_password_user == RateLimitSpec(limit=3, window_s=600)
