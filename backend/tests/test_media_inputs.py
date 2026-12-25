"""Small inputs of the media API: the file-name header, display names, cursors and the upload
settings (owner decision D16: bounded so that no value can switch a limit off)."""

import uuid
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.conftest import make_settings
from visioniq.core.pagination import Cursor, decode_cursor, encode_cursor
from visioniq.modules.media.filenames import FileNameError, display_name, file_name_from_header

# ── Content-Disposition ───────────────────────────────────────


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (None, None),
        ("attachment", None),
        ('attachment; filename="photo.jpg"', "photo.jpg"),
        ("attachment; filename=photo.jpg", "photo.jpg"),
        ('inline; filename="a \\"quoted\\" name.png"', 'a "quoted" name.png'),
        ("attachment; filename*=UTF-8''%E2%82%AC%20rates.jpg", "€ rates.jpg"),
        ("attachment; filename*=utf-8'en'na%C3%AFve.webp", "naïve.webp"),
        ("attachment; filename=\"fallback.jpg\"; filename*=UTF-8''%E6%97%A5.jpg", "日.jpg"),
        ("attachment; FILENAME=upper.jpg", "upper.jpg"),
    ],
)
def test_file_name_header(header: str | None, expected: str | None) -> None:
    assert file_name_from_header(header) == expected


@pytest.mark.parametrize(
    "header",
    [
        "",
        "attachment; filename",
        'attachment; filename="unterminated',
        "attachment; filename=a; filename=b",
        "attachment; filename*=ISO-8859-1''caf%E9.jpg",
        "attachment; filename*=UTF-8''%FF%FE.jpg",
        "attachment; filename*=UTF-8''bad%2",
        "attachment; filename*=UTF-8''has space.jpg",
        'attachment; filename="tab\there"',
        "attachment; filename=" + "a" * 3000,
        "attachment, filename=x.jpg",
    ],
)
def test_malformed_file_name_headers_are_refused(header: str) -> None:
    with pytest.raises(FileNameError) as caught:
        file_name_from_header(header)
    assert "filename" not in str(caught.value).lower() or header not in str(caught.value)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("photo.jpg", "photo.jpg"),
        ("../../etc/passwd", "passwd"),
        ("C:\\Users\\someone\\Desktop\\holiday.png", "holiday.png"),
        ("/absolute/path/to/image.webp", "image.webp"),
        ("evil\u202egnp.exe", "evilgnp.exe"),  # right-to-left override removed
        ("zero\u200bwidth.jpg", "zerowidth.jpg"),
        ("line\nbreak\r\ttab.jpg", "linebreaktab.jpg"),
        ("  lots   of\u3000space  .jpg ", "lots of space .jpg"),
        ("cafe\u0301.jpg", "café.jpg"),  # NFC
        ("..", "image.jpg"),
        ("", "image.jpg"),
        ("folder/", "image.jpg"),
        ("\u0000\u0007", "image.jpg"),
        ("x" * 300 + ".jpg", "x" * 255),
    ],
)
def test_display_names_are_sanitised(name: str, expected: str) -> None:
    assert display_name(name, fallback="image.jpg") == expected


def test_display_name_defaults_to_the_fallback() -> None:
    assert display_name(None, fallback="image.png") == "image.png"


# ── cursors ───────────────────────────────────────────────────

CURSOR = Cursor(datetime(2026, 11, 24, 15, 30, 1, 123456, tzinfo=UTC), uuid.uuid4())


def test_cursor_round_trips() -> None:
    assert decode_cursor(encode_cursor(CURSOR)) == CURSOR


def test_cursor_keeps_other_utc_offsets_exactly() -> None:
    cursor = Cursor(
        datetime(2026, 1, 1, 12, tzinfo=timezone(timedelta(hours=5, minutes=30))), uuid.uuid4()
    )
    assert decode_cursor(encode_cursor(cursor)) == cursor


@pytest.mark.parametrize(
    "value",
    [
        "",
        "not base64!",
        encode_cursor(CURSOR) + "=",
        encode_cursor(CURSOR)[:-2],
        "a" * 201,
        "MjAyNi0xMS0yNFQxNTozMDowMQ",  # a timestamp without an ID
        "MjAyNi0xMS0yNFQxNTozMDowMXxub3QtYS11dWlk",  # an ID that is not a UUID
        "MjAyNi0xMS0yNFQxNTozMDowMXwwMDAwMDAwMC0wMDAwLTAwMDAtMDAwMC0wMDAwMDAwMDAwMDA",  # naive
    ],
)
def test_foreign_or_edited_cursors_are_refused(value: str) -> None:
    assert decode_cursor(value) is None


# ── settings ──────────────────────────────────────────────────


def test_upload_limit_defaults_are_the_approved_values(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)

    assert settings.max_image_bytes == 20 * 1024 * 1024 == 20_971_520
    assert settings.max_image_pixels == 40_000_000
    assert settings.media_min_free_bytes == 1024**3
    assert settings.upload_concurrency == 2


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_image_bytes", 0),
        ("max_image_bytes", -1),
        ("max_image_bytes", 100 * 1024 * 1024 + 1),
        ("max_image_pixels", 0),
        ("max_image_pixels", 89_478_486),  # above Pillow's own bomb threshold
        ("media_min_free_bytes", 0),
        ("upload_concurrency", 0),
        ("upload_concurrency", 17),
    ],
)
def test_upload_limits_cannot_be_switched_off(tmp_path: Path, field: str, value: int) -> None:
    with pytest.raises(ValidationError):
        make_settings(tmp_path, **{field: value})


def test_upload_limits_come_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, database_url_env: None
) -> None:
    from visioniq.core.config import Settings

    monkeypatch.setenv("VISIONIQ_MAX_IMAGE_BYTES", "1048576")
    monkeypatch.setenv("VISIONIQ_MAX_IMAGE_PIXELS", "1000000")

    settings = Settings(_env_file=None)

    assert (settings.max_image_bytes, settings.max_image_pixels) == (1_048_576, 1_000_000)
