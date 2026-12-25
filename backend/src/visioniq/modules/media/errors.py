"""Client errors for media requests. Messages are safe to show and never repeat the uploaded
content, its file name or a storage location."""

from visioniq.core.errors import AppError


def _megabytes(size: int) -> str:
    mib = size / (1024 * 1024)
    return f"{mib:g} MiB" if mib >= 1 else f"{size:,} bytes"


class UnsupportedMediaTypeError(AppError):
    """The declared type or the file signature is not JPEG, PNG or WebP."""

    status_code = 415
    code = "unsupported_media_type"
    message = "Only JPEG, PNG and WebP images are accepted."


class MediaTypeMismatchError(AppError):
    """The declared ``Content-Type`` names one accepted format, the content is another."""

    status_code = 415
    code = "media_type_mismatch"
    message = "The file's content does not match its declared type."


class ImageInvalidError(AppError):
    """Corrupt, truncated or malformed, or using an unsupported feature. ``reason`` is for logs
    only."""

    status_code = 422
    code = "image_invalid"
    message = "The image is corrupt, incomplete or uses a feature that is not supported."

    def __init__(self, reason: str, message: str | None = None) -> None:
        self.reason = reason
        super().__init__(message)


class TooManyPixelsError(AppError):
    status_code = 422
    code = "image_too_many_pixels"

    def __init__(self, max_pixels: int) -> None:
        super().__init__(f"The image has more than {max_pixels:,} pixels.")


class UploadTooLargeError(AppError):
    status_code = 413
    code = "payload_too_large"

    def __init__(self, max_bytes: int) -> None:
        # The rest of the body is never read, so the connection cannot be reused.
        super().__init__(
            f"The image is larger than {_megabytes(max_bytes)}.", headers={"Connection": "close"}
        )


class UploadTimeoutError(AppError):
    status_code = 408
    code = "request_timeout"
    message = "The upload took too long. Please try again."

    def __init__(self) -> None:
        super().__init__(headers={"Connection": "close"})


class FileNameInvalidError(AppError):
    status_code = 422
    code = "file_name_invalid"
    message = "The file name in the Content-Disposition header could not be read."


class CursorInvalidError(AppError):
    status_code = 422
    code = "cursor_invalid"
    message = "The pagination cursor is not valid."
