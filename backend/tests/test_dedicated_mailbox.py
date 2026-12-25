"""Dedicated mailbox onboarding. No test connects to an external provider."""

import getpass
import runpy
import secrets
import smtplib
import ssl
import stat
import subprocess
from unittest.mock import Mock, patch

import pytest

from tests.conftest import BACKEND_ROOT

mailbox = runpy.run_path(str(BACKEND_ROOT.parent / "scripts" / "setup_mailbox.py"))


@pytest.fixture
def prompt(monkeypatch):
    address = f"{secrets.token_hex(8)}@gmail.com"
    password = secrets.token_hex(8)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: address)
    monkeypatch.setattr(
        "getpass.getpass", lambda _: " ".join(password[i : i + 4] for i in range(0, 16, 4))
    )
    with patch("smtplib.SMTP_SSL") as smtp:
        yield address, password, smtp


def test_private_sender_setup(tmp_path, prompt, capsys, monkeypatch):
    address, password, smtp = prompt
    directory = tmp_path / "gmail"
    mailbox["setup"](directory)
    client = smtp.return_value.__enter__.return_value
    client.login.assert_called_once_with(address, password)
    client.sendmail.assert_not_called()
    client.send_message.assert_not_called()
    assert smtp.call_args.args == ("smtp.gmail.com", 465)
    tls = smtp.call_args.kwargs["context"]
    assert tls.check_hostname and tls.verify_mode == ssl.CERT_REQUIRED
    assert tls.minimum_version >= ssl.TLSVersion.TLSv1_2
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    sender = (directory / "sender.env").read_text()
    assert f"VisionIQ No Reply <{address}>" in sender
    assert f"VISIONIQ_SMTP_USERNAME={address}" in sender
    assert (directory / "smtp-password").read_text().strip() == password
    with pytest.raises(SystemExit, match="already exist"):
        mailbox["setup"](directory)
    monkeypatch.setenv("COMPOSE_PROJECT_NAME", "old-project")
    monkeypatch.setenv("VISIONIQ_SMTP_HOST", "unexpected.invalid")
    weights = tmp_path / "weights"
    weights.mkdir()
    monkeypatch.setenv("WEIGHTS_DIR", str(weights))
    with patch("subprocess.run") as run:
        mailbox["start_local"](directory)
        first = (directory / "local.env").read_text()
        mailbox["start_local"](directory)
        assert (directory / "local.env").read_text() == first
        assert first.startswith("COMPOSE_PROJECT_NAME=viq_mailbox_")
        assert run.call_count == 8
        for offset in (0, 4):
            config, build, seed, launch = run.call_args_list[offset : offset + 4]
            assert config.args[0][-2:] == ["config", "--quiet"]
            assert build.args[0][-1] == "build"
            assert f"{weights.resolve()}:/input:ro" in seed.args[0]
            assert seed.args[0][-3:] == ["model-worker", "python", "-"]
            assert seed.kwargs["stdin"].name.endswith("import_models.py")
            assert launch.args[0][-6:] == [
                "up",
                "-d",
                "--no-build",
                "--wait",
                "--wait-timeout",
                "240",
            ]
        for call in run.call_args_list:
            assert "COMPOSE_PROJECT_NAME" not in call.kwargs["env"]
            assert "VISIONIQ_SMTP_HOST" not in call.kwargs["env"]
            assert "docker-compose.mailbox.yml" in call.args[0]
            assert "docker-compose.dev.yml" not in call.args[0]
            assert password not in str(call)
    for path in directory.iterdir():
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    captured = capsys.readouterr()
    assert password not in first + sender + captured.out + captured.err


@pytest.mark.parametrize("reason", ["input", "echo", "address", "password", "refused", "tls"])
def test_failed_setup_never_creates_settings(tmp_path, prompt, monkeypatch, reason, capsys):
    _, password, smtp = prompt
    if reason == "input":
        monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    elif reason == "echo":
        monkeypatch.setattr("getpass.getpass", Mock(side_effect=getpass.GetPassWarning))
    elif reason == "address":
        monkeypatch.setattr("builtins.input", lambda _: "a@gmail.com\nOTHER=value")
    elif reason == "password":
        monkeypatch.setattr("getpass.getpass", lambda _: "short")
    elif reason == "refused":
        smtp.return_value.__enter__.return_value.login.side_effect = (
            smtplib.SMTPAuthenticationError(535, password.encode())
        )
    else:
        smtp.side_effect = ssl.SSLError(password)
    directory = tmp_path / "gmail"
    with pytest.raises(SystemExit) as exc:
        mailbox["setup"](directory)
    if reason not in ("refused", "tls"):
        smtp.assert_not_called()
    assert not directory.exists()
    captured = capsys.readouterr()
    assert password not in str(exc.value) + captured.out + captured.err


def test_model_import_failure_prevents_partial_start(tmp_path, monkeypatch):
    folder = tmp_path / "gmail"
    folder.mkdir()
    monkeypatch.setenv("WEIGHTS_DIR", str(tmp_path / "missing"))
    failure = subprocess.CalledProcessError(1, ["docker", "compose", "run"])
    with patch("subprocess.run", side_effect=[None, None, failure]) as run:
        with pytest.raises(SystemExit, match="WEIGHTS_DIR"):
            mailbox["start_local"](folder)
        assert run.call_count == 3
        assert "-v" not in run.call_args.args[0]
        assert "run" in run.call_args.args[0]
