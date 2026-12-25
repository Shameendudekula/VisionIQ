"""The video container check (modules/media/videos.py) and byte ranges (core/downloads.py), as
units: no database, no app."""

import io
import struct

import pytest

from visioniq.core.downloads import parse_range
from visioniq.modules.media.videos import (
    VideoInfo,
    VideoInvalidError,
    VideoUnsupportedError,
    _rotation,
    inspect_video,
    looks_like_video,
)


def container_fixture(
    width: int, height: int, *, audio: bool, brand: bytes, fps: int = 10
) -> bytes:
    """Synthetic ISO BMFF metadata for parser tests. No encoded video or audio."""

    def box(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I4s", 8 + len(payload), kind) + payload

    identity = struct.pack(">9i", 65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30)
    header = box(b"tkhd", bytes(40) + identity + struct.pack(">II", width << 16, height << 16))
    clock = box(b"mdhd", bytes(12) + struct.pack(">II", 1000, 2000))
    codec = box(b"stsd", struct.pack(">III4s", 0, 1, 8, b"mp4v"))
    timing = box(b"stts", struct.pack(">IIII", 0, 1, 2 * fps, 1000 // fps))
    handler = box(b"hdlr", bytes(8) + b"vide")
    tables = box(b"minf", box(b"stbl", codec + timing))
    tracks = box(b"trak", header + box(b"mdia", clock + handler + tables))
    if audio:
        tracks += box(b"trak", box(b"mdia", box(b"hdlr", bytes(8) + b"soun")))
    metadata = (
        box(b"udta", b"private-comment-should-be-removed")
        + box(b"meta", b"VisionIQ synthetic test clip")
        + box(b"uuid", b"+37.3349")
    )
    return (
        box(b"ftyp", brand + bytes(4)) + box(b"moov", tracks + metadata) + box(b"mdat", bytes(256))
    )


MP4 = container_fixture(160, 96, audio=True, brand=b"isom")
MOV = container_fixture(128, 72, audio=False, brand=b"qt  ")
PRIVATE = (b"private-comment-should-be-removed", b"VisionIQ synthetic test clip", b"+37.3349")
ONE = 0x10000


def _inspect(
    data: bytes, *, max_pixels: int = 10**7, max_duration_s: int = 600
) -> tuple[VideoInfo, bytes]:
    handle = io.BytesIO(data)
    info = inspect_video(handle, len(data), max_pixels=max_pixels, max_duration_s=max_duration_s)
    return info, handle.getvalue()


def _rotated(data: bytes, matrix: tuple[int, int, int, int]) -> bytes:
    """``data`` with the first track header's matrix set to ``(a, b, c, d)``."""
    patched = bytearray(data)
    at = patched.find(b"tkhd")
    version = patched[at + 4]
    offset = at + 4 + 4 + (32 if version == 1 else 20) + 16
    a, b, c, d = matrix
    struct.pack_into(">9i", patched, offset, a, b, 0, c, d, 0, 0, 0, 0x40000000)
    return bytes(patched)


def test_an_mp4_is_described_and_cleaned_in_place() -> None:
    info, cleaned = _inspect(MP4)
    assert info.content_type == "video/mp4"
    assert (info.width, info.height) == (160, 96)
    assert info.codec == "mpeg4"
    assert info.frame_count == 20
    assert info.frame_rate == pytest.approx(10.0, abs=0.01)
    assert info.has_audio is True
    assert info.neutralised_boxes >= 1
    assert len(cleaned) == len(MP4)
    for text in PRIVATE:
        assert text not in cleaned
    # Cleaning twice finds nothing left to clean but describes the same video.
    again, twice = _inspect(cleaned)
    assert again.neutralised_boxes == 0
    assert twice == cleaned


def test_a_quicktime_movie() -> None:
    info, cleaned = _inspect(MOV)
    assert info.content_type == "video/quicktime"
    assert (info.width, info.height) == (128, 72)
    assert info.has_audio is False
    assert b"+37.3349" in MOV
    assert b"+37.3349" not in cleaned


@pytest.mark.parametrize(
    ("matrix", "degrees", "size"),
    [
        ((ONE, 0, 0, ONE), 0, (160, 96)),
        ((0, ONE, -ONE, 0), 90, (96, 160)),
        ((-ONE, 0, 0, -ONE), 180, (160, 96)),
        ((0, -ONE, ONE, 0), 270, (96, 160)),
    ],
)
def test_rotation_swaps_the_displayed_size(
    matrix: tuple[int, int, int, int], degrees: int, size: tuple[int, int]
) -> None:
    a, b, c, d = matrix
    assert _rotation((a, b, 0, c, d, 0, 0, 0, 0x40000000)) == degrees
    info, _ = _inspect(_rotated(MP4, matrix))
    assert (info.width, info.height) == size


def test_limits() -> None:
    with pytest.raises(VideoUnsupportedError) as pixels:
        _inspect(MP4, max_pixels=160 * 96 - 1)
    assert pixels.value.reason == "too_many_pixels"
    with pytest.raises(VideoUnsupportedError) as duration:
        _inspect(MP4, max_duration_s=1)
    assert duration.value.reason == "too_long"


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"\x00" * 8, "too_small"),
        (MP4[: len(MP4) // 3], None),  # truncated
        (b"\x00\x00\x00\x10ftypisom\x00\x00\x00\x00" + b"\x00" * 64, None),
        (b"garbage" * 100, None),
    ],
)
def test_broken_files_are_refused(data: bytes, reason: str | None) -> None:
    with pytest.raises(VideoInvalidError) as caught:
        _inspect(data)
    if reason is not None:
        assert caught.value.reason == reason
    assert caught.value.reason  # always a short machine-readable reason


def test_the_first_bytes_of_a_video() -> None:
    assert looks_like_video(MP4[:16])
    assert looks_like_video(MOV[:16])
    assert not looks_like_video(b"\x89PNG\r\n\x1a\n........")
    assert not looks_like_video(b"short")


# ── byte ranges ───────────────────────────────────────────────


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (None, None),
        ("", None),
        ("bytes=0-99", (0, 99)),
        ("bytes=100-", (100, 999)),
        ("bytes=-100", (900, 999)),
        ("bytes=-5000", (0, 999)),
        ("bytes=990-5000", (990, 999)),
        ("bytes=999-999", (999, 999)),
        ("bytes=1000-", "invalid"),
        ("bytes=50-10", "invalid"),
        ("bytes=-0", "invalid"),
        ("bytes=-", "invalid"),
        ("bytes=0-1,5-6", None),  # several ranges: the whole file
        ("items=0-1", None),
        ("bytes=abc", None),
    ],
)
def test_ranges(header: str | None, expected: object) -> None:
    assert parse_range(header, 1000) == expected


def test_oversize_range_and_empty_object() -> None:
    assert parse_range("bytes=" + "9" * 5000 + "-", 1000) == "invalid"
    assert parse_range("bytes=-1", 0) == "invalid"
