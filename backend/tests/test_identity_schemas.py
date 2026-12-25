"""Auth request schemas: email syntax and normalisation, display names, password rules."""

import pytest
from pydantic import BaseModel, ValidationError

from visioniq.modules.identity.schemas import (
    GENERIC_ACCEPTED_MESSAGE,
    AcceptedResponse,
    ChangePasswordRequest,
    EmailRequest,
    LoginRequest,
    UpdateMeRequest,
    VerifyEmailRequest,
)

GOOD_PASSWORD = "violet orbit lantern 42"


def error_types(exc: ValidationError) -> list[str]:
    return [str(err["type"]) for err in exc.errors()]


# ── Email ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("alice@example.com", "alice@example.com"),
        ("Alice@Example.COM", "alice@example.com"),
        ("  bob@example.org ", "bob@example.org"),
        ("first.last+tag@sub.example.co.uk", "first.last+tag@sub.example.co.uk"),
        ("user@xn--bcher-kva.example", "user@xn--bcher-kva.example"),
    ],
)
def test_valid_addresses_are_normalised(value: str, expected: str) -> None:
    assert EmailRequest(email=value).email == expected


@pytest.mark.parametrize(
    "value",
    [
        "",
        "plainaddress",
        "a@b",
        "a..b@example.com",
        '"quoted"@example.com',
        "a@[192.0.2.1]",
        "Name <a@example.com>",
        "ü@example.com",  # ASCII only
        "user@bücher.example",  # ASCII only, also for domains
        "a@example.com\nBcc: x@example.com",  # header injection attempt
        "user@example.test",  # special-use domains are not relaxed (P18)
        "user@localhost",
        "user@example.invalid",
        "x" * 300 + "@example.com",
    ],
)
def test_invalid_addresses_are_rejected(value: str) -> None:
    with pytest.raises(ValidationError) as info:
        EmailRequest(email=value)
    assert set(error_types(info.value)) <= {"email_invalid", "string_too_long"}


def test_email_errors_never_quote_the_address() -> None:
    with pytest.raises(ValidationError) as info:
        EmailRequest(email="secret-local-part@example.test")
    for err in info.value.errors():
        assert "secret-local-part" not in str(err["msg"])
        assert "example.test" not in str(err["msg"])


def test_login_only_normalises_the_email() -> None:
    assert LoginRequest(email=" Alice@Example.COM ", password="x").email == "alice@example.com"
    # Not syntax-checked: such an address cannot belong to an account and is treated as unknown.
    assert LoginRequest(email="not-an-email", password="x").email == "not-an-email"


# ── Display name ──────────────────────────────────────────────


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("  Ada Lovelace  ", "Ada Lovelace"),
        ("José", "José"),  # NFC
        ("שרה כהן", "שרה כהן"),  # Hebrew
        ("مريم", "مريم"),  # Arabic
        ("‏مريم", "‏مريم"),  # right-to-left mark is allowed
        ("Ana‎", "Ana‎"),  # left-to-right mark is allowed
        ("؜نور", "؜نور"),  # Arabic letter mark is allowed
        ("👩🏽‍💻 Dev", "👩🏽‍💻 Dev"),  # emoji ZWJ sequence
        ("x" * 100, "x" * 100),
        # At least one visible character is enough; invisible ones may accompany it.
        ("李", "李"),  # a single ideograph
        ("7", "7"),
        ("🙂", "🙂"),  # a symbol (So)
        ("नमस्ते", "नमस्ते"),  # Devanagari: letters with combining marks
        ("Ana\u200d", "Ana\u200d"),  # a zero-width joiner next to visible letters
        ("\u3164Ada", "\u3164Ada"),  # a Hangul filler next to visible letters
    ],
)
def test_valid_display_names(value: str, expected: str) -> None:
    assert UpdateMeRequest(display_name=value).display_name == expected


@pytest.mark.parametrize(
    ("value", "error"),
    [
        ("", "display_name_empty"),
        ("   \t ", "display_name_empty"),
        ("x" * 101, "display_name_too_long"),
        ("bad\x00name", "display_name_invalid_characters"),
        ("bad\nname", "display_name_invalid_characters"),
        ("bad\x7fname", "display_name_invalid_characters"),
        ("bad\x85name", "display_name_invalid_characters"),
        ("bad\ud800name", "display_name_invalid_characters"),
        *[(f"evil{chr(c)}name", "display_name_invalid_characters") for c in range(0x202A, 0x202F)],
        *[(f"evil{chr(c)}name", "display_name_invalid_characters") for c in range(0x2066, 0x206A)],
        # Security review F9: names that render as nothing.
        ("\u200e", "display_name_not_visible"),  # left-to-right mark alone
        ("\u200f", "display_name_not_visible"),  # right-to-left mark alone
        ("\u061c", "display_name_not_visible"),  # Arabic letter mark alone
        ("\u200b", "display_name_not_visible"),  # zero-width space
        (" \u200b ", "display_name_not_visible"),  # trimmed to a zero-width space
        ("\u200b\u200c\u200d", "display_name_not_visible"),  # zero-width space and joiners
        ("\u2060", "display_name_not_visible"),  # word joiner
        ("\ufeff", "display_name_not_visible"),  # byte order mark
        ("\u00ad", "display_name_not_visible"),  # soft hyphen
        ("\u0301", "display_name_not_visible"),  # a lone combining mark
        ("\u034f", "display_name_not_visible"),  # combining grapheme joiner
        ("\u20dd", "display_name_not_visible"),  # a lone enclosing mark
        ("\u3164", "display_name_not_visible"),  # Hangul filler
        ("\u3164 \u3164", "display_name_not_visible"),
        ("\u115f\u1160", "display_name_not_visible"),  # Hangul choseong and jungseong fillers
        ("\uffa0", "display_name_not_visible"),  # halfwidth Hangul filler
        ("\u2800", "display_name_not_visible"),  # blank Braille pattern
        ("\ue000", "display_name_not_visible"),  # private use
        ("\u200e\u3164\u0301\ufeff", "display_name_not_visible"),
    ],
)
def test_invalid_display_names(value: str, error: str) -> None:
    with pytest.raises(ValidationError) as info:
        UpdateMeRequest(display_name=value)
    assert error_types(info.value) == [error]


def test_display_name_length_is_checked_after_nfc() -> None:
    assert UpdateMeRequest(display_name="é" * 100).display_name == "é" * 100


# ── Passwords ─────────────────────────────────────────────────


def test_verify_email_applies_the_password_policy() -> None:
    request = VerifyEmailRequest(token="t", password=GOOD_PASSWORD, display_name="Ada")
    assert request.password == GOOD_PASSWORD  # never altered; the hasher applies NFC
    with pytest.raises(ValidationError) as info:
        VerifyEmailRequest(token="t", password="too short", display_name="Ada")
    assert error_types(info.value) == ["password_too_short"]


def test_password_errors_never_echo_the_password() -> None:
    with pytest.raises(ValidationError) as info:
        VerifyEmailRequest(token="t", password="hunter2-secret", display_name="Ada")
    assert "hunter2-secret" not in str(info.value.errors(include_input=False))


def test_change_rejects_reusing_the_current_password() -> None:
    with pytest.raises(ValidationError) as info:
        ChangePasswordRequest(current_password=GOOD_PASSWORD, new_password=GOOD_PASSWORD)
    errors = info.value.errors()
    assert [err["type"] for err in errors] == ["password_reused"]
    assert errors[0]["loc"] == ("new_password",)


def test_change_applies_the_policy_to_the_new_password_only() -> None:
    request = ChangePasswordRequest(current_password="old", new_password=GOOD_PASSWORD)
    assert request.current_password == "old"
    with pytest.raises(ValidationError) as info:
        ChangePasswordRequest(current_password=GOOD_PASSWORD, new_password="short")
    assert error_types(info.value) == ["password_too_short"]


# ── Unknown fields ────────────────────────────────────────────


def test_patch_me_refuses_an_email_field() -> None:
    with pytest.raises(ValidationError) as info:
        UpdateMeRequest.model_validate({"display_name": "Ada", "email": "x@example.com"})
    assert error_types(info.value) == ["extra_forbidden"]


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (EmailRequest, {"email": "a@example.com", "password": "x"}),
        (LoginRequest, {"email": "a@example.com", "password": "x", "remember": True}),
        (
            VerifyEmailRequest,
            {"token": "t", "password": GOOD_PASSWORD, "display_name": "A", "email": "a@x.com"},
        ),
        (
            ChangePasswordRequest,
            {"current_password": "a", "new_password": GOOD_PASSWORD, "user_id": "x"},
        ),
    ],
)
def test_every_request_forbids_unknown_fields(
    model: type[BaseModel], payload: dict[str, object]
) -> None:
    with pytest.raises(ValidationError):
        model.model_validate(payload)


def test_accepted_response_is_the_generic_message() -> None:
    assert AcceptedResponse().model_dump() == {"message": GENERIC_ACCEPTED_MESSAGE}
