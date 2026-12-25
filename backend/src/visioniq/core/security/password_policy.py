"""Password policy for new passwords (Phase 2.3; ADR-0006, docs/security.md).

Rules, all evaluated on the NFC-normalised password that :func:`prepare_password` hashes:

- at least :data:`PASSWORD_MIN_CODE_POINTS` Unicode code points;
- at most :data:`~visioniq.core.security.passwords.PASSWORD_MAX_BYTES` UTF-8 bytes;
- whitespace is significant and never trimmed; there are no character-composition rules;
- not on the common-password blocklist, compared case-insensitively (NFC, then case-folded);
- at a password change, not identical to the current password.

Messages never contain the password. Rejected passwords are reported by reason only.

**Blocklist status:** no list is bundled. Bundling the proposed third-party list is waiting for
verification and approval of its contents, provenance and licence (gate U4), so
:func:`default_password_policy` currently uses an empty blocklist and every other rule.
:class:`PasswordBlocklist` is the extension point once a verified list is approved.
"""

import hmac
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from typing import Final

from visioniq.core.security.passwords import (
    InvalidPasswordError,
    InvalidPasswordReason,
    prepare_password,
)

PASSWORD_MIN_CODE_POINTS: Final = 15


class PasswordRejection(StrEnum):
    EMPTY = "empty"
    TOO_SHORT = "too_short"
    TOO_LONG = "too_long"
    INVALID_CHARACTERS = "invalid_characters"
    COMMON = "common"
    REUSED = "reused"


_MESSAGES: Final[dict[PasswordRejection, str]] = {
    PasswordRejection.EMPTY: "Enter a password.",
    PasswordRejection.TOO_SHORT: (
        f"Use at least {PASSWORD_MIN_CODE_POINTS} characters. A passphrase of several words works "
        "well."
    ),
    PasswordRejection.TOO_LONG: "The password is too long.",
    PasswordRejection.INVALID_CHARACTERS: "The password contains characters that are not allowed.",
    PasswordRejection.COMMON: "This password is too common. Choose a different one.",
    PasswordRejection.REUSED: "The new password must be different from the current one.",
}

_FROM_HASHER_REASON: Final[dict[InvalidPasswordReason, PasswordRejection]] = {
    InvalidPasswordReason.EMPTY: PasswordRejection.EMPTY,
    InvalidPasswordReason.TOO_LONG: PasswordRejection.TOO_LONG,
    InvalidPasswordReason.INVALID_CHARACTERS: PasswordRejection.INVALID_CHARACTERS,
}


class PasswordPolicyError(ValueError):
    """A new password breaks the policy. ``str(error)`` is a fixed, user-facing message."""

    def __init__(self, reason: PasswordRejection) -> None:
        self.reason = reason
        super().__init__(_MESSAGES[reason])


def blocklist_key(password: str) -> str:
    """Case-insensitive comparison form: NFC, case-folded, then NFC again (case folding can
    produce decomposed sequences, e.g. for some Greek letters)."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", password).casefold())


@dataclass(frozen=True, slots=True)
class PasswordBlocklist:
    """Common passwords, stored in :func:`blocklist_key` form."""

    entries: frozenset[str]

    @classmethod
    def empty(cls) -> "PasswordBlocklist":
        return cls(frozenset())

    @classmethod
    def from_lines(cls, lines: Iterable[str]) -> "PasswordBlocklist":
        """One password per line. Only the line terminator is removed (whitespace inside or
        around a password is significant); blank lines are skipped."""
        keys = set()
        for line in lines:
            password = line.removesuffix("\n").removesuffix("\r")
            if password:
                keys.add(blocklist_key(password))
        return cls(frozenset(keys))

    def __len__(self) -> int:
        return len(self.entries)

    def contains(self, password: str) -> bool:
        return blocklist_key(password) in self.entries


@dataclass(frozen=True, slots=True)
class PasswordPolicy:
    blocklist: PasswordBlocklist

    def check(self, password: str) -> None:
        """Raise :class:`PasswordPolicyError` unless ``password`` may be set as a new password."""
        try:
            prepare_password(password)  # NFC, strict UTF-8, 1..PASSWORD_MAX_BYTES bytes
        except InvalidPasswordError as exc:
            raise PasswordPolicyError(_FROM_HASHER_REASON[exc.reason]) from None
        if len(unicodedata.normalize("NFC", password)) < PASSWORD_MIN_CODE_POINTS:
            raise PasswordPolicyError(PasswordRejection.TOO_SHORT)
        if self.blocklist.contains(password):
            raise PasswordPolicyError(PasswordRejection.COMMON)

    def check_change(self, new_password: str, *, current_password: str) -> None:
        """:meth:`check`, and reject a new password identical to the current one. "Identical"
        means the same bytes after NFC, i.e. the same password the hasher would see; a
        different letter case is a different password. Both values come from the request, so
        no hashing is needed."""
        self.check(new_password)
        self.check_not_reused(new_password, current_password=current_password)

    @staticmethod
    def check_not_reused(new_password: str, *, current_password: str) -> None:
        """The reuse rule alone, for callers that have already applied :meth:`check`."""
        try:
            current = prepare_password(current_password)
            new = prepare_password(new_password)
        except InvalidPasswordError:
            return  # an unhashable value cannot be the stored password, so it is not a reuse
        if hmac.compare_digest(new, current):
            raise PasswordPolicyError(PasswordRejection.REUSED)


@lru_cache(maxsize=1)
def default_password_policy() -> PasswordPolicy:
    """The policy the API applies. Blocklist: empty until a verified list is approved (U4)."""
    return PasswordPolicy(blocklist=PasswordBlocklist.empty())
