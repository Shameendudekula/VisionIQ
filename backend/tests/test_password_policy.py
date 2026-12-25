"""Password policy: length in code points, byte limit, case-insensitive blocklist, reuse."""

import unicodedata

import pytest

from visioniq.core.security.password_policy import (
    PASSWORD_MIN_CODE_POINTS,
    PasswordBlocklist,
    PasswordPolicy,
    PasswordPolicyError,
    PasswordRejection,
    blocklist_key,
    default_password_policy,
)
from visioniq.core.security.passwords import PASSWORD_MAX_BYTES

# Test-only list written for these tests (no third-party data; see gate U4).
TEST_BLOCKLIST = PasswordBlocklist.from_lines(
    ["correcthorsebatterystaple\n", "Straße-Straße-Straße\r\n", "\n", "  spaced  password  \n"]
)
POLICY = PasswordPolicy(blocklist=TEST_BLOCKLIST)
GOOD = "violet orbit lantern 42"


def rejection(password: str, policy: PasswordPolicy = POLICY) -> PasswordRejection:
    with pytest.raises(PasswordPolicyError) as info:
        policy.check(password)
    return info.value.reason


def test_a_long_passphrase_is_accepted() -> None:
    POLICY.check(GOOD)


def test_minimum_is_15_code_points() -> None:
    assert PASSWORD_MIN_CODE_POINTS == 15
    POLICY.check("a" * 15)
    assert rejection("a" * 14) is PasswordRejection.TOO_SHORT


def test_length_is_counted_after_nfc() -> None:
    # 14 decomposed "é" (e + combining acute) are 28 code points but 14 after NFC.
    decomposed = "é" * 14
    assert len(decomposed) == 28
    assert rejection(decomposed) is PasswordRejection.TOO_SHORT
    POLICY.check("é" * 15)


def test_length_counts_code_points_not_bytes() -> None:
    POLICY.check("密" * 15)  # 45 bytes, 15 code points
    assert rejection("😀" * 14) is PasswordRejection.TOO_SHORT  # 56 bytes, 14 code points


def test_whitespace_counts_and_is_not_trimmed() -> None:
    POLICY.check(" " * 15)  # no composition rules; only the blocklist judges weak content
    assert rejection("   abc   ") is PasswordRejection.TOO_SHORT


def test_byte_limit_is_applied_after_nfc() -> None:
    POLICY.check("a" * PASSWORD_MAX_BYTES)
    assert rejection("a" * (PASSWORD_MAX_BYTES + 1)) is PasswordRejection.TOO_LONG
    # 512 decomposed "é" are 1,536 bytes as sent, but 1,024 bytes after NFC.
    assert len(("é" * 512).encode()) > PASSWORD_MAX_BYTES
    POLICY.check("é" * 512)


def test_empty_and_unencodable_passwords_are_rejected() -> None:
    assert rejection("") is PasswordRejection.EMPTY
    assert rejection("\ud800" * 20) is PasswordRejection.INVALID_CHARACTERS


@pytest.mark.parametrize(
    "password",
    [
        "correcthorsebatterystaple",
        "CorrectHorseBatteryStaple",
        "CORRECTHORSEBATTERYSTAPLE",
        "STRASSE-STRASSE-STRASSE",  # case folding maps ß to ss
        "strasse-strasse-strasse",
        "Straße-Straße-Straße",
        "  SPACED  PASSWORD  ",
    ],
)
def test_blocklist_matches_case_insensitively(password: str) -> None:
    assert rejection(password) is PasswordRejection.COMMON


def test_blocklist_matches_composed_and_decomposed_forms() -> None:
    policy = PasswordPolicy(blocklist=PasswordBlocklist.from_lines(["café-café-café-café"]))
    decomposed = unicodedata.normalize("NFD", "CAFÉ-CAFÉ-CAFÉ-CAFÉ")
    assert decomposed != "CAFÉ-CAFÉ-CAFÉ-CAFÉ"
    assert rejection(decomposed, policy) is PasswordRejection.COMMON


def test_blocklist_whitespace_is_significant() -> None:
    POLICY.check("correcthorsebatterystaple ")
    POLICY.check("spaced password")


def test_blocklist_key_is_nfc_casefold_nfc() -> None:
    assert blocklist_key("Straße") == "strasse"
    assert blocklist_key("É") == "é"
    assert unicodedata.is_normalized("NFC", blocklist_key("ᾈ"))


def test_blocklist_loader_skips_blank_lines_only() -> None:
    assert len(TEST_BLOCKLIST) == 3
    assert TEST_BLOCKLIST.contains("  spaced  password  ")


def test_reusing_the_current_password_is_rejected() -> None:
    with pytest.raises(PasswordPolicyError) as info:
        POLICY.check_change(GOOD, current_password=GOOD)
    assert info.value.reason is PasswordRejection.REUSED


def test_reuse_compares_the_nfc_form() -> None:
    composed = "café au lait au matin"
    decomposed = unicodedata.normalize("NFD", composed)
    with pytest.raises(PasswordPolicyError):
        POLICY.check_change(decomposed, current_password=composed)


def test_a_different_case_is_not_a_reuse() -> None:
    POLICY.check_change(GOOD.upper(), current_password=GOOD)


def test_change_still_applies_every_rule() -> None:
    with pytest.raises(PasswordPolicyError) as info:
        POLICY.check_change("short", current_password=GOOD)
    assert info.value.reason is PasswordRejection.TOO_SHORT


def test_an_unhashable_current_password_is_never_a_reuse() -> None:
    PasswordPolicy.check_not_reused(GOOD, current_password="")
    PasswordPolicy.check_not_reused(GOOD, current_password="a" * (PASSWORD_MAX_BYTES + 1))


def test_messages_never_contain_the_password() -> None:
    secret = "correcthorsebatterystaple"
    for candidate in (secret, secret[:5], "x" * 2000):
        with pytest.raises(PasswordPolicyError) as info:
            POLICY.check(candidate)
        assert candidate not in str(info.value)
        assert secret[:5] not in str(info.value)


def test_default_policy_has_no_bundled_blocklist_until_u4_is_approved() -> None:
    policy = default_password_policy()
    assert len(policy.blocklist) == 0
    policy.check("correcthorsebatterystaple")  # the other rules still apply
    with pytest.raises(PasswordPolicyError):
        policy.check("too short")
