"""The strict container parsers (:mod:`visioniq.modules.media.containers`), one malformed
structure at a time: each rejection has its own reason code, and well-formed edge cases (fill
bytes, standalone markers) are still accepted."""

import struct
from collections.abc import Callable

import pytest

from tests import media_support as ms
from visioniq.modules.media.containers import (
    CleanedContainer,
    MalformedImageError,
    UnsupportedImageError,
    clean_jpeg,
    clean_png,
    clean_webp,
)

SOI, EOI = b"\xff\xd8", b"\xff\xd9"
FRAME = ms.jpeg_segment(0xC0, b"\x08\x00\x08\x00\x08\x01\x01\x11\x00")
SCAN = ms.jpeg_segment(0xDA, b"\x01\x01\x00\x00\x3f\x00")


def _first_frame(data: bytes) -> bytes:
    start = data.index(b"\xff\xc0")
    length = struct.unpack(">H", data[start + 2 : start + 4])[0]
    return data[start : start + 2 + length]


def _with_second_frame(data: bytes) -> bytes:
    frame = _first_frame(data)
    position = data.index(frame) + len(frame)
    return data[:position] + frame + data[position:]


JPEG_CASES: list[tuple[str, Callable[[], bytes], str]] = [
    ("signature", lambda: b"\xff\xd8\x00\x00", "jpeg_signature"),
    ("no-marker", lambda: SOI + b"\xff\xe0\x00\x02" + b"\x00\x00", "jpeg_marker_expected"),
    ("only-fill-bytes", lambda: SOI + b"\xff\xff\xff", "jpeg_truncated"),
    ("stuffed-byte-outside-scan", lambda: SOI + b"\xff\x00", "jpeg_marker_invalid"),
    ("second-soi", lambda: SOI + SOI, "jpeg_marker_invalid"),
    ("no-length", lambda: SOI + b"\xff\xe0\x00", "jpeg_truncated"),
    ("short-length", lambda: SOI + b"\xff\xe0\x00\x01", "jpeg_segment_length"),
    ("two-frames", lambda: _with_second_frame(ms.jpeg()), "jpeg_multiple_frames"),
    ("short-frame", lambda: SOI + ms.jpeg_segment(0xC0, b"\x08\x00") + EOI, "jpeg_frame_header"),
    (
        "height-in-dnl",
        lambda: SOI + ms.jpeg_segment(0xC0, b"\x08\x00\x00\x00\x08\x01\x01\x11\x00") + EOI,
        "jpeg_dimensions_deferred",
    ),
    ("scan-before-frame", lambda: SOI + SCAN + b"\x00" + EOI, "jpeg_scan_before_frame"),
    ("frame-without-scan", lambda: SOI + FRAME + EOI, "jpeg_no_image_data"),
    ("scan-without-end", lambda: SOI + FRAME + SCAN + b"\x12\x34", "jpeg_truncated"),
]


@pytest.mark.parametrize(
    ("make", "reason"), [case[1:] for case in JPEG_CASES], ids=[case[0] for case in JPEG_CASES]
)
def test_malformed_jpeg(make: Callable[[], bytes], reason: str) -> None:
    with pytest.raises(MalformedImageError) as caught:
        clean_jpeg(make())
    assert caught.value.reason == reason


def test_two_frames_are_unsupported_rather_than_malformed() -> None:
    with pytest.raises(UnsupportedImageError):
        clean_jpeg(_with_second_frame(ms.jpeg()))


def test_jpeg_fill_bytes_before_a_marker_are_accepted() -> None:
    base = ms.jpeg()

    cleaned = clean_jpeg(base[:-2] + b"\xff\xff" + EOI)

    assert cleaned.data.endswith(EOI)
    assert ms.decoded(cleaned.data).size == (48, 32)


def test_standalone_markers_are_copied_and_left_to_the_decoder() -> None:
    """TEM carries no length; the parser copies it, and Pillow then refuses the file, so the
    upload is rejected as invalid (tested in test_media_images)."""
    base = ms.jpeg()

    cleaned = clean_jpeg(base[:2] + b"\xff\x01" + base[2:])

    assert cleaned.data.startswith(SOI + b"\xff\x01")


# ── PNG ───────────────────────────────────────────────────────

IHDR = ms.png_chunk(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 0, 0, 0, 0))
IEND = ms.png_chunk(b"IEND", b"")
SIGNATURE = b"\x89PNG\r\n\x1a\n"

PNG_CASES: list[tuple[str, Callable[[], bytes], str]] = [
    ("signature", lambda: b"\x89PNX\r\n\x1a\n" + IHDR + IEND, "png_signature"),
    ("truncated-header", lambda: SIGNATURE + b"\x00\x00\x00", "png_truncated"),
    (
        "bad-chunk-type",
        lambda: SIGNATURE + IHDR + ms.png_chunk(b"1DAT", b"x") + IEND,
        "png_chunk_type",
    ),
    (
        "zero-width",
        lambda: (
            SIGNATURE + ms.png_chunk(b"IHDR", struct.pack(">IIBBBBB", 0, 8, 8, 0, 0, 0, 0)) + IEND
        ),
        "png_dimensions",
    ),
    ("second-header", lambda: ms.insert_png_chunks(ms.png(), [IHDR]), "png_header_repeated"),
    ("no-image-data", lambda: SIGNATURE + IHDR + IEND, "png_no_image_data"),
    ("no-end", lambda: ms.png()[: -len(IEND)], "png_truncated"),
    ("header-not-first", lambda: SIGNATURE + IEND + IHDR, "png_header"),
]


@pytest.mark.parametrize(
    ("make", "reason"), [case[1:] for case in PNG_CASES], ids=[case[0] for case in PNG_CASES]
)
def test_malformed_png(make: Callable[[], bytes], reason: str) -> None:
    with pytest.raises(MalformedImageError) as caught:
        clean_png(make())
    assert caught.value.reason == reason


# ── WebP ──────────────────────────────────────────────────────


def riff(*chunks: tuple[bytes, bytes], size_adjust: int = 0) -> bytes:
    body = b"".join(
        kind + struct.pack("<I", len(data)) + data + (b"\x00" if len(data) % 2 else b"")
        for kind, data in chunks
    )
    payload = b"WEBP" + body
    return b"RIFF" + struct.pack("<I", len(payload) + size_adjust) + payload


def vp8(width: int = 8, height: int = 8, *, start_code: bytes = b"\x9d\x01\x2a") -> bytes:
    return b"\x00\x00\x00" + start_code + struct.pack("<HH", width, height) + bytes(8)


def vp8l(width: int = 8, height: int = 8, *, signature: int = 0x2F, version: int = 0) -> bytes:
    bits = (width - 1) | ((height - 1) << 14) | (version << 29)
    return bytes((signature,)) + struct.pack("<I", bits) + bytes(8)


def vp8x(flags: int = 0, width: int = 8, height: int = 8) -> bytes:
    return (
        bytes((flags, 0, 0, 0))
        + (width - 1).to_bytes(3, "little")
        + (height - 1).to_bytes(3, "little")
    )


WEBP_CASES: list[tuple[str, Callable[[], bytes], str]] = [
    ("signature", lambda: b"RIFX" + riff((b"VP8L", vp8l()))[4:], "webp_signature"),
    ("riff-size-past-end", lambda: riff((b"VP8L", vp8l()), size_adjust=100), "webp_riff_size"),
    ("chunk-past-riff", lambda: riff((b"VP8L", vp8l()), size_adjust=-4), "webp_chunk_length"),
    ("vp8-start-code", lambda: riff((b"VP8 ", vp8(start_code=b"\x00\x00\x00"))), "webp_vp8_header"),
    ("vp8l-signature", lambda: riff((b"VP8L", vp8l(signature=0x2E))), "webp_vp8l_header"),
    ("vp8l-version", lambda: riff((b"VP8L", vp8l(version=1))), "webp_vp8l_version"),
    ("vp8-zero-width", lambda: riff((b"VP8 ", vp8(width=0))), "webp_dimensions"),
    ("vp8x-short", lambda: riff((b"VP8X", vp8x()[:9]), (b"VP8L", vp8l())), "webp_vp8x_header"),
    (
        "anim-chunk",
        lambda: riff((b"VP8X", vp8x()), (b"ANIM", bytes(6)), (b"VP8L", vp8l())),
        "webp_animated",
    ),
    ("animation-flag", lambda: riff((b"VP8X", vp8x(0x02)), (b"VP8L", vp8l())), "webp_animated"),
    ("no-image", lambda: riff((b"VP8X", vp8x()), (b"ICCP", b"icc!")), "webp_image_chunks"),
    (
        "two-images",
        lambda: riff((b"VP8X", vp8x()), (b"VP8L", vp8l()), (b"VP8L", vp8l())),
        "webp_image_chunks",
    ),
    ("first-chunk", lambda: riff((b"ICCP", b"icc!"), (b"VP8L", vp8l())), "webp_first_chunk"),
    ("empty", lambda: riff(), "webp_no_image_data"),
]


@pytest.mark.parametrize(
    ("make", "reason"),
    [case[1:] for case in WEBP_CASES],
    ids=[case[0] for case in WEBP_CASES],
)
def test_malformed_webp(make: Callable[[], bytes], reason: str) -> None:
    with pytest.raises(MalformedImageError) as caught:
        clean_webp(make())
    assert caught.value.reason == reason


def test_webp_truncated_chunk_header() -> None:
    data = riff((b"VP8L", vp8l()))
    payload = data[8:] + b"XMP "  # four bytes of a chunk header inside the RIFF size
    with pytest.raises(MalformedImageError) as caught:
        clean_webp(b"RIFF" + struct.pack("<I", len(payload)) + payload)
    assert caught.value.reason == "webp_truncated"


def test_webp_header_dimensions_are_read_from_each_layout() -> None:
    simple_lossy: CleanedContainer = clean_webp(riff((b"VP8 ", vp8(30, 20))))
    simple_lossless = clean_webp(riff((b"VP8L", vp8l(31, 21))))
    extended = clean_webp(riff((b"VP8X", vp8x(0, 32, 22)), (b"VP8L", vp8l(32, 22))))

    assert (simple_lossy.width, simple_lossy.height) == (30, 20)
    assert (simple_lossless.width, simple_lossless.height) == (31, 21)
    assert (extended.width, extended.height) == (32, 22)
