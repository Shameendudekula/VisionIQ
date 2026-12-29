"""Invitation tokens (visioniq.core.security.invites): binding, expiry, tampering, the CLI."""

import json
import time
from pathlib import Path

import pytest

from visioniq.core.security.invites import (
    MAX_LIFETIME_S,
    InviteCheck,
    check_invite,
    invite_link,
    issue_invite,
    main,
)

SECRET = b"i" * 16 + b"n" * 16 + b"v" * 8
EMAIL = "reviewer@example.org"
NOW = 1_800_000_000.0


def test_an_invitation_is_valid_for_its_address_only() -> None:
    token = issue_invite(SECRET, EMAIL, lifetime_s=86_400, now=NOW)
    assert check_invite(SECRET, EMAIL, token, now=NOW + 60) is InviteCheck.VALID
    assert check_invite(SECRET, "  Reviewer@Example.ORG ", token, now=NOW) is InviteCheck.VALID
    assert check_invite(SECRET, "other@example.org", token, now=NOW) is InviteCheck.INVALID


def test_the_address_is_not_in_the_token() -> None:
    token = issue_invite(SECRET, EMAIL, lifetime_s=86_400, now=NOW)
    assert "reviewer" not in token and "example" not in token


def test_invitations_expire() -> None:
    token = issue_invite(SECRET, EMAIL, lifetime_s=3600, now=NOW)
    assert check_invite(SECRET, EMAIL, token, now=NOW + 3599) is InviteCheck.VALID
    assert check_invite(SECRET, EMAIL, token, now=NOW + 3600) is InviteCheck.EXPIRED


def test_another_secret_or_any_change_invalidates() -> None:
    token = issue_invite(SECRET, EMAIL, lifetime_s=86_400, now=NOW)
    assert check_invite(b"x" * 40, EMAIL, token, now=NOW) is InviteCheck.INVALID
    version, expires, nonce, mac = token.split(".")
    later = str(int(expires) + 86_400)  # extending the expiry breaks the signature
    assert check_invite(SECRET, EMAIL, f"v1.{later}.{nonce}.{mac}", now=NOW) is InviteCheck.INVALID
    flipped = ("A" if nonce[0] != "A" else "B") + nonce[1:]
    assert check_invite(SECRET, EMAIL, f"v1.{expires}.{flipped}.{mac}", now=NOW) is (
        InviteCheck.INVALID
    )


@pytest.mark.parametrize(
    "token",
    [None, "", "v1", "v2.1.AAAAAAAAAAAAAAAA." + "A" * 43, "v1.x.y.z", "v1." + "9" * 200],
)
def test_malformed_tokens_are_invalid(token: str | None) -> None:
    assert check_invite(SECRET, EMAIL, token, now=NOW) is InviteCheck.INVALID


def test_lifetimes_are_bounded() -> None:
    with pytest.raises(ValueError):
        issue_invite(SECRET, EMAIL, lifetime_s=MAX_LIFETIME_S + 1)
    with pytest.raises(ValueError):
        issue_invite(SECRET, EMAIL, lifetime_s=59)
    with pytest.raises(ValueError):
        issue_invite(SECRET, "  ", lifetime_s=3600)


def test_the_link_carries_the_token_and_the_address() -> None:
    link = invite_link("https://app.example.org/", "a+b@example.org", "v1.1.n.m")
    assert link == "https://app.example.org/register#invite=v1.1.n.m&email=a%2Bb%40example.org"


def test_the_cli_prints_a_working_link_and_never_the_secret(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "s" * 20 + "e" * 20
    monkeypatch.setenv("VISIONIQ_INVITE_SECRET", secret)
    assert main(["--email", EMAIL, "--days", "2", "--app-url", "https://app.example.org"]) == 0
    out = capsys.readouterr().out.strip()
    assert secret not in out
    assert out.startswith("https://app.example.org/register#invite=v1.")
    token = out.split("invite=")[1].split("&")[0]
    assert check_invite(secret.encode(), EMAIL, token) is InviteCheck.VALID
    assert check_invite(secret.encode(), EMAIL, token, now=time.time() + 3 * 86_400) is (
        InviteCheck.EXPIRED
    )


@pytest.mark.parametrize(
    "argv",
    [
        ["--email", EMAIL, "--app-url", "https://a.example.org"],  # no secret
        ["--email", EMAIL, "--days", "31", "--app-url", "https://a.example.org"],
        ["--email", EMAIL, "--app-url", "http://a.example.org"],  # not https
    ],
)
def test_the_cli_refuses_bad_input(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VISIONIQ_INVITE_SECRET", raising=False)
    if "--days" in argv or "http://a.example.org" in argv:
        monkeypatch.setenv("VISIONIQ_INVITE_SECRET", "q" * 40)
    with pytest.raises(SystemExit) as exited:
        main(argv)
    assert exited.value.code == 2


def test_the_cli_reads_the_secret_from_the_azure_parameters_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("VISIONIQ_INVITE_SECRET", raising=False)
    secret = "p" * 48
    other = "other-deployment-secret-value-x"
    parameters = tmp_path / "azure.parameters.json"
    parameters.write_text(
        json.dumps(
            {"parameters": {"inviteSecret": {"value": secret}, "smtpPassword": {"value": other}}}
        )
    )
    argv = ["--email", EMAIL, "--app-url", "https://a.example.org"]
    assert main([*argv, "--parameters-file", str(parameters)]) == 0
    out = capsys.readouterr().out
    assert secret not in out and other not in out
    token = out.strip().split("invite=")[1].split("&")[0]
    assert check_invite(secret.encode(), EMAIL, token) is InviteCheck.VALID

    parameters.write_text(json.dumps({"parameters": {"smtpPassword": {"value": other}}}))
    with pytest.raises(SystemExit) as exited:
        main([*argv, "--parameters-file", str(parameters)])
    assert exited.value.code == 2
    captured = capsys.readouterr()
    assert other not in captured.out + captured.err
