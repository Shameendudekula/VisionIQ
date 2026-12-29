"""Client-facing identity errors. Messages are generic: none reveals whether an account exists,
which check failed, or anything about a token beyond "invalid" or "expired"."""

from visioniq.core.errors import AppError


class InvalidCredentialsError(AppError):
    """Login failed: unknown address, wrong password, inactive or unverified account alike."""

    status_code = 401
    code = "invalid_credentials"
    message = "The email address or password is incorrect."


class CurrentPasswordIncorrectError(AppError):
    """Password change: the current password is wrong. 403, not 401: the session is valid."""

    status_code = 403
    code = "invalid_credentials"
    message = "The current password is incorrect."


class UnauthenticatedError(AppError):
    status_code = 401
    code = "unauthenticated"
    message = "Sign in to continue."


class VerificationTokenInvalidError(AppError):
    """Unknown, already used, replaced or malformed link."""

    status_code = 400
    code = "verification_token_invalid"
    message = "This verification link is not valid. Request a new one."


class VerificationTokenExpiredError(AppError):
    status_code = 400
    code = "verification_token_expired"
    message = "This verification link has expired. Request a new one."


class InvitationRequiredError(AppError):
    """Invitation-only registration, and the request carried no invitation."""

    status_code = 403
    code = "invitation_required"
    message = "Registration on this deployment is by invitation. Open the link in your invitation."


class InvitationInvalidError(AppError):
    """Wrong address, tampered, malformed or issued with another secret."""

    status_code = 403
    code = "invitation_invalid"
    message = "This invitation is not valid for this email address. Ask for a new invitation."


class InvitationExpiredError(AppError):
    status_code = 403
    code = "invitation_expired"
    message = "This invitation has expired. Ask for a new invitation."
