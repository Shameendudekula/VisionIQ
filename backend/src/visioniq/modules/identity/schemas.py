"""Request and response bodies for ``/api/v1/auth`` (Phase 2.3; contracts in docs/api-design.md).

Validation messages are fixed strings and never contain the submitted value (the error handler
also drops pydantic's ``input`` and ``ctx``). Every request model forbids unknown fields, so for
example ``PATCH /auth/me`` with ``email`` is a 422, not a silently ignored field.
"""

import unicodedata
import uuid
from datetime import datetime
from typing import Annotated, Final, Literal

from email_validator import EmailNotValidError, validate_email
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
)
from pydantic_core import PydanticCustomError

from visioniq.core.security.password_policy import (
    PasswordPolicy,
    PasswordPolicyError,
    default_password_policy,
)
from visioniq.modules.identity.models import (
    DISPLAY_NAME_MAX_LENGTH,
    EMAIL_MAX_LENGTH,
    normalize_email,
)

GENERIC_ACCEPTED_MESSAGE: Final = (
    "If the address can be registered or verified, an email will be sent with further instructions."
)
# Generous bound applied before any parsing; the body limit (16 KiB) caps everything else.
EMAIL_INPUT_MAX_LENGTH: Final = 320

# Bidirectional embedding, override and isolate controls: they can make a name render as a
# different string (e.g. reversed). Right-to-left scripts and the plain direction marks
# U+200E, U+200F and U+061C remain allowed.
_BIDI_CONTROLS: Final = frozenset(
    chr(code) for code in (*range(0x202A, 0x202F), *range(0x2066, 0x206A))
)
# Letters and symbols that nevertheless render as blank space: the Hangul fillers (Unicode
# Default_Ignorable_Code_Point although their category is Lo) and the blank Braille pattern.
_BLANK_GRAPHIC_CHARACTERS: Final = frozenset("\u115f\u1160\u3164\uffa0\u2800")
# Unicode general categories whose characters draw a glyph of their own: letters, numbers,
# punctuation and symbols. Not visible on their own: separators (spaces), marks (they combine
# with a preceding character), and format, private-use and unassigned code points (zero-width
# spaces and joiners, direction marks, the byte order mark, ...).
_VISIBLE_CATEGORIES: Final = frozenset("LNPS")


def _is_visible(character: str) -> bool:
    return (
        unicodedata.category(character)[0] in _VISIBLE_CATEGORIES
        and character not in _BLANK_GRAPHIC_CHARACTERS
    )


def validate_email_address(value: str) -> str:
    """Syntax-check an address (ASCII only, no DNS) and return its stored form.

    Uses ``email-validator`` without deliverability checks, then the existing
    :func:`normalize_email` (trimmed, lower-cased). Special-use domains such as ``.test`` are
    rejected by the library and deliberately not relaxed.
    """
    candidate = value.strip()
    if not candidate.isascii():
        raise PydanticCustomError("email_invalid", "Enter a valid email address.")
    try:
        result = validate_email(candidate, check_deliverability=False, allow_smtputf8=False)
    except EmailNotValidError:
        # The library's message can quote parts of the address; never pass it on.
        raise PydanticCustomError("email_invalid", "Enter a valid email address.") from None
    ascii_email = result.ascii_email
    if ascii_email is None:  # pragma: no cover - always set when allow_smtputf8=False
        raise PydanticCustomError("email_invalid", "Enter a valid email address.")
    normalized = normalize_email(ascii_email)
    if len(normalized) > EMAIL_MAX_LENGTH:
        raise PydanticCustomError("email_invalid", "Enter a valid email address.")
    return normalized


def normalize_display_name(value: str) -> str:
    """NFC-normalised and trimmed; 1-100 characters; no control characters, lone surrogates or
    bidirectional embedding/override/isolate characters; at least one visible character.

    Invisible characters are still allowed *within* a name that has a visible one: zero-width
    joiners and direction marks are needed by emoji sequences and by some scripts. The database
    check (``ck_users_display_name_not_blank``) is the weaker backstop: not whitespace only."""
    name = unicodedata.normalize("NFC", value).strip()
    if not name:
        raise PydanticCustomError("display_name_empty", "Enter a display name.")
    if len(name) > DISPLAY_NAME_MAX_LENGTH:
        raise PydanticCustomError(
            "display_name_too_long", f"Use at most {DISPLAY_NAME_MAX_LENGTH} characters."
        )
    for character in name:
        if unicodedata.category(character) in ("Cc", "Cs") or character in _BIDI_CONTROLS:
            raise PydanticCustomError(
                "display_name_invalid_characters",
                "The display name contains characters that are not allowed.",
            )
    if not any(_is_visible(character) for character in name):
        raise PydanticCustomError(
            "display_name_not_visible",
            "The display name must contain at least one visible character.",
        )
    return name


def _check_new_password(value: str) -> str:
    try:
        default_password_policy().check(value)
    except PasswordPolicyError as exc:
        raise PydanticCustomError(f"password_{exc.reason.value}", str(exc)) from None
    return value  # never altered: the hasher applies NFC itself


EmailAddress = Annotated[
    str, Field(max_length=EMAIL_INPUT_MAX_LENGTH), AfterValidator(validate_email_address)
]
# Login accepts any string and only normalises it: an address that fails syntax validation
# cannot belong to an account, and the login path must treat it like any unknown address.
LoginEmail = Annotated[
    str, Field(max_length=EMAIL_INPUT_MAX_LENGTH), AfterValidator(normalize_email)
]
DisplayName = Annotated[str, AfterValidator(normalize_display_name)]
NewPassword = Annotated[str, AfterValidator(_check_new_password)]


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False, frozen=True)


class EmailRequest(_Request):
    """``POST /auth/register`` and ``POST /auth/resend-verification``."""

    email: EmailAddress


class RegisterRequest(EmailRequest):
    """``POST /auth/register``. ``invite`` is needed only on invitation-only deployments."""

    invite: str | None = Field(default=None, max_length=128)


class VerifyEmailRequest(_Request):
    token: str
    password: NewPassword
    display_name: DisplayName


class LoginRequest(_Request):
    email: LoginEmail
    password: str


class UpdateMeRequest(_Request):
    theme: Literal["dark", "light"] | None = None
    display_name: DisplayName


class ChangePasswordRequest(_Request):
    current_password: str
    new_password: NewPassword

    @field_validator("new_password")
    @classmethod
    def _new_password_differs(cls, value: str, info: ValidationInfo) -> str:
        # Runs after NewPassword's policy check; current_password is validated first (field
        # order), so it is present here unless it was itself invalid.
        current = info.data.get("current_password")
        if isinstance(current, str):
            try:
                PasswordPolicy.check_not_reused(value, current_password=current)
            except PasswordPolicyError as exc:
                raise PydanticCustomError(f"password_{exc.reason.value}", str(exc)) from None
        return value


class AcceptedResponse(BaseModel):
    message: str = GENERIC_ACCEPTED_MESSAGE


class VerifiedResponse(BaseModel):
    status: Literal["verified"] = "verified"


class PublicUser(BaseModel):
    theme: str
    id: uuid.UUID
    email: str
    display_name: str
    created_at: datetime


class PublicWorkspace(BaseModel):
    id: uuid.UUID
    name: str


class CurrentUserResponse(BaseModel):
    user: PublicUser
    workspace: PublicWorkspace
