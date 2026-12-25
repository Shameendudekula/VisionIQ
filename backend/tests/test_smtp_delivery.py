"""Signup through the durable outbox and an authenticated loopback TLS relay."""

import re
from email import message_from_bytes, policy
from uuid import uuid4

import pytest
import yaml
from pydantic import ValidationError

from tests import test_auth_production_api, test_smtp_child
from tests.conftest import BACKEND_ROOT, make_notifier_production_settings
from tests.support.fake_smtp import FakeSmtpServer, Script
from visioniq.modules.notifications.deadline import DEFAULT_TIMING
from visioniq.modules.notifications.dispatcher import Dispatcher
from visioniq.modules.notifications.email import SmtpSender, create_sender

tls_files = test_smtp_child.tls_files
production = test_auth_production_api.production
post = test_auth_production_api.post


def test_smtp_override_isolates_credentials():
    override = yaml.safe_load((BACKEND_ROOT.parent / "docker-compose.smtp.yml").read_text())
    services = override["services"]
    assert set(services) == {"api", "frontend", "notifier"}
    assert [s for s, config in services.items() if config.get("secrets")] == ["notifier"]
    env = services["notifier"]["environment"]
    assert env["VISIONIQ_SMTP_PASSWORD"] == ""
    assert env["VISIONIQ_SMTP_PASSWORD_FILE"] == "/run/secrets/visioniq_smtp_password"
    assert services["notifier"]["secrets"] == ["visioniq_smtp_password"]
    assert "VISIONIQ_SMTP_PASSWORD_FILE:?" in override["secrets"]["visioniq_smtp_password"]["file"]
    api = services["api"]["environment"]
    assert api["VISIONIQ_ENVIRONMENT"] == env["VISIONIQ_ENVIRONMENT"] == "production"
    assert api["VISIONIQ_SESSION_COOKIE_SECURE"] == "true"
    args = services["frontend"]["build"]["args"]
    assert not args["NEXT_PUBLIC_MAILPIT_PORT"]
    assert args["NEXT_PUBLIC_API_URL"] == env["VISIONIQ_PUBLIC_APP_URL"] + "/api/v1"
    assert api["VISIONIQ_CORS_ORIGINS"] == env["VISIONIQ_PUBLIC_APP_URL"]


@pytest.mark.parametrize("content", [None, b"", b"  ", b"\xff", b"a\nb", b"a\0", b"a" * 4097])
def test_bad_password_files_fail_closed(tmp_path, content):
    path = tmp_path / "secret"
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(ValidationError, match="password file|SMTP_PASSWORD_FILE"):
        make_notifier_production_settings(tmp_path, smtp_username="mailer", smtp_password_file=path)


@pytest.mark.parametrize("mode", ["no_user", "both", "relative", "plaintext"])
def test_invalid_secret_configuration(tmp_path, mode):
    path = tmp_path / "secret"
    secret = uuid4().hex
    path.write_text(secret)
    with pytest.raises(ValidationError) as error:
        make_notifier_production_settings(
            tmp_path,
            smtp_password_file=path.name if mode == "relative" else path,
            smtp_password=secret if mode == "both" else "",
            smtp_username=" " if mode == "no_user" else "mailer",
            smtp_security="none" if mode == "plaintext" else "ssl",
        )
    assert secret not in str(error.value)


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]", "app.local", "app.test:bad"])
def test_production_links_reject_local_or_invalid_destinations(tmp_path, host):
    with pytest.raises(ValidationError, match="VISIONIQ_PUBLIC_APP_URL") as error:
        make_notifier_production_settings(tmp_path, public_app_url=f"https://{host}")
    assert host not in str(error.value)


@pytest.mark.integration
async def test_signup_via_authenticated_smtp(
    production, sessions, tmp_path, tls_files, monkeypatch
):
    address = f"{uuid4()}@example.org"
    password = uuid4().hex
    credentials = {"email": address, "password": password}
    async with production.client() as client:
        assert (await post(client, "register", {"email": address})).status_code == 202
        assert (await post(client, "login", credentials)).status_code == 401
    secret = uuid4().hex
    path = tmp_path / "secret"
    path.write_bytes((secret + "\r\n").encode())
    monkeypatch.setenv("VISIONIQ_SMTP_PASSWORD_FILE", str(path))
    monkeypatch.setenv("VISIONIQ_SMTP_PASSWORD", "")
    monkeypatch.setenv("VISIONIQ_SMTP_USERNAME", "mailer")
    cert, key = tls_files
    script = Script(
        tls_context=test_smtp_child._server_context(cert, key), username="mailer", password=secret
    )
    with FakeSmtpServer(script) as server:
        settings = make_notifier_production_settings(
            tmp_path,
            smtp_host="localhost",
            smtp_port=server.port,
            email_from="VisionIQ No Reply <test-sender@notify.visioniq-selfhosted.net>",
        )
        assert secret not in repr(settings) and secret not in settings.model_dump_json()
        sender = create_sender(settings, timing=DEFAULT_TIMING)
        assert isinstance(sender, SmtpSender)
        monkeypatch.setattr(sender, "_env", {"SSL_CERT_FILE": str(cert)})
        dispatcher = Dispatcher(
            sessions=sessions,
            sender=sender,
            public_app_url=settings.public_app_url,
            email_from=settings.email_from,
            timing=DEFAULT_TIMING,
        )
        assert dispatcher.dispatch_once() == 1
        assert dispatcher.dispatch_once() == 0
        assert server.observed.auth == ["PLAIN"]
        assert len(server.observed.messages) == 1
        message = message_from_bytes(server.observed.messages[0], policy=policy.default)
    assert message["From"] == settings.email_from and message["To"] == address
    body = message.get_content()
    assert message["Auto-Submitted"] == "auto-generated"
    assert "Welcome to VisionIQ!" in body and "Please do not reply." in body
    assert "localhost" not in body
    links = re.findall(r"https://app\.example\.test/verify-email#token=([\w-]+)", body)
    assert len(links) == 1
    verification = {"token": links[0], "password": password, "display_name": "Inspector"}
    async with production.client() as client:
        assert (await post(client, "verify-email", verification)).status_code == 201
        assert (await post(client, "verify-email", verification)).status_code == 400
        assert (await post(client, "login", credentials)).status_code == 200
        assert "__Host-viq_session" in client.cookies
