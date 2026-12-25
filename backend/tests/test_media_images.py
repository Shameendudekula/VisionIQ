"""Upload validation and metadata removal (ADR-0012, point 6; ADR-0013, point 2), without HTTP.

ADR-0012 requires four verifications, each covered here for JPEG, PNG and WebP:

1. the decoded pixels are identical before and after cleaning;
2. for each of the eight EXIF orientations, the upright image (``ImageOps.exif_transpose``) is
   identical before and after cleaning, and the recorded width and height match it;
3. parsing the stored file finds none of the removed data (GPS, thumbnail, XMP, comments, text);
4. the ICC profile is byte-identical.

Plus the colour structures (PNG colour chunks, JPEG ``APP14 Adobe``), signature and type checks,
malformed, truncated, polyglot, animated and decompression-bomb files, and the pixel limit.
"""

import io
import struct
from collections.abc import Callable
from typing import Literal

import pytest
from PIL import Image, ImageOps, JpegImagePlugin

from tests import media_support as ms
from visioniq.modules.media import images
from visioniq.modules.media.errors import (
    ImageInvalidError,
    MediaTypeMismatchError,
    TooManyPixelsError,
    UnsupportedMediaTypeError,
)
from visioniq.modules.media.exif import EXIF_PREFIX, orientation_block, read_orientation
from visioniq.modules.media.images import ImageFormat, PreparedImage, prepare_image

LIMIT = 40_000_000
Builder = Callable[..., bytes]
BUILDERS: dict[ImageFormat, Builder] = {
    ImageFormat.JPEG: ms.jpeg,
    ImageFormat.PNG: ms.png,
    ImageFormat.WEBP: ms.webp,
}
FORMATS = list(BUILDERS)


def prepare(data: bytes, image_format: ImageFormat, max_pixels: int = LIMIT) -> PreparedImage:
    return prepare_image(data, image_format, max_pixels=max_pixels)


def pixels(data: bytes) -> tuple[str, tuple[int, int], bytes]:
    image = ms.decoded(data)
    return image.mode, image.size, image.tobytes()


def upright(data: bytes) -> Image.Image:
    image = ImageOps.exif_transpose(ms.decoded(data))
    assert image is not None
    return image


def assert_no_markers(data: bytes) -> None:
    for name, marker in ms.MARKERS.items():
        assert marker not in data, f"{name} metadata survived cleaning"


# ── 1. pixels unchanged ───────────────────────────────────────


@pytest.mark.parametrize("image_format", FORMATS)
def test_decoded_pixels_are_identical_after_cleaning(image_format: ImageFormat) -> None:
    original = BUILDERS[image_format](exif=ms.exif_block(3))

    prepared = prepare(original, image_format)

    assert pixels(prepared.data) == pixels(original)
    assert prepared.data != original  # the metadata did change


@pytest.mark.parametrize("progressive", [False, True])
def test_jpeg_scans_are_copied_unchanged(progressive: bool) -> None:
    # Same encoder output without the removable segments: Pillow would warn about the
    # deliberately malformed MPF segment if the original itself were decoded.
    reference = ms.jpeg(size=(96, 64), exif=ms.exif_block(1), progressive=progressive)
    original = ms.jpeg(
        size=(96, 64),
        exif=ms.exif_block(1),
        progressive=progressive,
        extra_segments=ms.jpeg_metadata_segments(),
    )

    prepared = prepare(original, ImageFormat.JPEG)

    assert pixels(prepared.data) == pixels(reference)
    # Everything from the first scan to EOI (tables, scans, restart markers) is copied verbatim.
    first_scan = original.index(b"\xff\xda")
    assert prepared.data[prepared.data.index(b"\xff\xda") :] == original[first_scan:]


# ── 2. all eight orientations ─────────────────────────────────


@pytest.mark.parametrize("orientation", range(1, 9))
@pytest.mark.parametrize("image_format", FORMATS)
def test_every_orientation_is_kept_and_shown_upright(
    image_format: ImageFormat, orientation: int
) -> None:
    original = BUILDERS[image_format](size=(6, 4), exif=ms.exif_block(orientation))
    before = upright(original)

    prepared = prepare(original, image_format)
    after = upright(prepared.data)

    assert prepared.orientation == orientation
    assert after.tobytes() == before.tobytes()
    assert (prepared.width, prepared.height) == after.size == before.size
    expected_size = (4, 6) if orientation >= 5 else (6, 4)
    assert after.size == expected_size
    assert dict(ms.decoded(prepared.data).getexif()) == {0x0112: orientation}


@pytest.mark.parametrize("byte_order", ["II", "MM"])
def test_little_and_big_endian_exif_are_both_read(byte_order: str) -> None:
    original = ms.jpeg(exif=ms.exif_block(8, byte_order=byte_order))

    assert prepare(original, ImageFormat.JPEG).orientation == 8


@pytest.mark.parametrize("image_format", FORMATS)
def test_without_exif_there_is_no_orientation_and_no_exif_block(image_format: ImageFormat) -> None:
    prepared = prepare(BUILDERS[image_format](), image_format)

    assert prepared.orientation is None
    assert prepared.metadata_problem is None
    assert (prepared.width, prepared.height) == (48, 32)
    assert b"Exif" not in prepared.data
    assert not ms.decoded(prepared.data).getexif()


# ── 3. removed metadata is gone ───────────────────────────────


def test_jpeg_metadata_is_removed() -> None:
    original = ms.jpeg(
        exif=ms.exif_block(6),
        extra_segments=ms.jpeg_metadata_segments(),
        trailing=b"PK\x03\x04" + ms.MARKERS["trailing"],
    )
    for marker in ms.MARKERS.values():
        if marker != ms.MARKERS["text"] and marker != ms.MARKERS["ztext"]:
            assert marker in original  # the fixture really carries it

    prepared = prepare(original, ImageFormat.JPEG)

    assert_no_markers(prepared.data)
    stored = ms.decoded(prepared.data)
    assert isinstance(stored, JpegImagePlugin.JpegImageFile)
    assert dict(stored.getexif()) == {0x0112: 6}
    assert not stored.getexif().get_ifd(0x8825)  # no GPS directory
    assert stored.applist == [
        ("APP0", b"JFIF\x00\x01\x02\x00\x00\x01\x00\x01\x00\x00"),  # thumbnail size zeroed
        ("APP1", EXIF_PREFIX + orientation_block(6)),
    ]
    assert "comment" not in stored.info
    assert "xmp" not in stored.info
    assert "photoshop" not in stored.info
    assert prepared.data.endswith(b"\xff\xd9")


def test_png_metadata_is_removed() -> None:
    original = ms.png(exif=ms.exif_block(2), text=True) + ms.MARKERS["trailing"]

    prepared = prepare(original, ImageFormat.PNG)

    assert_no_markers(prepared.data)
    kinds = [kind for kind, _ in ms.png_chunks(prepared.data)]
    assert kinds == [b"IHDR", b"eXIf", b"IDAT", b"IEND"]
    stored = ms.decoded(prepared.data)
    assert dict(stored.getexif()) == {0x0112: 2}
    assert not set(stored.info) & {"Comment", "Description", "XML:com.adobe.xmp", "xmp"}
    assert prepared.data.endswith(ms.png_chunk(b"IEND", b""))


def test_webp_metadata_is_removed() -> None:
    original = ms.webp(
        exif=ms.exif_block(7), xmp=b"<x:xmpmeta>" + ms.MARKERS["xmp"] + b"</x:xmpmeta>"
    )
    original = ms.webp_with_extra_chunk(
        original, b"ZZZZ", ms.MARKERS["unknown"], trailing=ms.MARKERS["trailing"]
    )

    prepared = prepare(original, ImageFormat.WEBP)

    assert_no_markers(prepared.data)
    chunks = ms.webp_chunks(prepared.data)
    assert [kind for kind, _ in chunks] == [b"VP8X", b"VP8L", b"EXIF"]
    assert chunks[0][1][0] == 0x08  # only the EXIF flag: no XMP, ICC or animation flag
    assert chunks[2][1] == orientation_block(7)
    stored = ms.decoded(prepared.data)
    assert dict(stored.getexif()) == {0x0112: 7}
    assert "xmp" not in stored.info
    assert len(prepared.data) == 8 + struct.unpack("<I", prepared.data[4:8])[0]


# ── 4. colour information is kept ─────────────────────────────


@pytest.mark.parametrize(
    "profile", [ms.srgb_profile(), ms.large_icc_profile()], ids=["srgb", "large"]
)
@pytest.mark.parametrize("image_format", FORMATS)
def test_icc_profile_is_byte_identical(image_format: ImageFormat, profile: bytes) -> None:
    original = BUILDERS[image_format](exif=ms.exif_block(1), icc=profile)
    assert ms.decoded(original).info["icc_profile"] == profile

    prepared = prepare(original, image_format)

    assert ms.decoded(prepared.data).info["icc_profile"] == profile
    assert pixels(prepared.data) == pixels(original)


def test_large_jpeg_icc_profile_keeps_all_its_segments() -> None:
    original = ms.jpeg(icc=ms.large_icc_profile())
    icc_segments = [p for m, p in ms.jpeg_segments(original) if m == 0xE2]
    assert len(icc_segments) == 3

    prepared = prepare(original, ImageFormat.JPEG)

    assert [p for m, p in ms.jpeg_segments(prepared.data) if m == 0xE2] == icc_segments


def test_png_colour_chunks_are_kept_byte_for_byte() -> None:
    colour = [
        ms.png_chunk(b"sRGB", b"\x00"),
        ms.png_chunk(b"gAMA", struct.pack(">I", 45455)),
        ms.png_chunk(
            b"cHRM", struct.pack(">8I", 31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000)
        ),
        ms.png_chunk(b"cICP", b"\x01\x0d\x00\x01"),
    ]
    original = ms.insert_png_chunks(ms.png(exif=ms.exif_block(5, everything=True)), colour)

    prepared = prepare(original, ImageFormat.PNG)

    for chunk in colour:
        assert chunk in prepared.data
    info = ms.decoded(prepared.data).info
    assert info["srgb"] == 0
    assert info["gamma"] == pytest.approx(0.45455)
    assert info["chromaticity"] == pytest.approx((0.3127, 0.329, 0.64, 0.33, 0.3, 0.6, 0.15, 0.06))


def test_png_palette_and_transparency_are_kept() -> None:
    image = ms.pattern((16, 8)).convert("P")
    original = ms.encoded(image, "PNG", transparency=3)

    prepared = prepare(original, ImageFormat.PNG)

    stored = ms.decoded(prepared.data)
    assert stored.mode == "P"
    assert stored.info["transparency"] == 3
    assert pixels(prepared.data) == pixels(original)


def test_jpeg_adobe_colour_transform_marker_is_kept() -> None:
    original = ms.jpeg(mode="CMYK", exif=ms.exif_block(1))
    adobe = [p for m, p in ms.jpeg_segments(original) if m == 0xEE]
    assert adobe
    assert adobe[0].startswith(b"Adobe")

    prepared = prepare(original, ImageFormat.JPEG)

    assert [p for m, p in ms.jpeg_segments(prepared.data) if m == 0xEE] == adobe
    assert ms.decoded(prepared.data).mode == "CMYK"
    assert pixels(prepared.data) == pixels(original)


def test_webp_alpha_flag_and_icc_flag_are_kept() -> None:
    original = ms.webp(mode="RGBA", icc=ms.srgb_profile(), lossless=False)

    prepared = prepare(original, ImageFormat.WEBP)

    flags = ms.webp_chunks(prepared.data)[0][1][0]
    assert flags & 0x20
    assert flags & 0x10
    assert ms.decoded(prepared.data).mode == "RGBA"
    assert pixels(prepared.data) == pixels(original)


# ── unreadable EXIF ───────────────────────────────────────────


@pytest.mark.parametrize(
    ("block", "problem"),
    [
        (b"XX\x00\x2a\x00\x00\x00\x08", "exif_byte_order_invalid"),
        (b"MM\x00\x2b\x00\x00\x00\x08\x00\x00", "exif_header_invalid"),
        (b"MM\x00\x2a\x00\x00\xff\xff", "exif_ifd_out_of_bounds"),
        (b"MM\x00\x2a\x00\x00\x00\x08\x00\x05", "exif_ifd_out_of_bounds"),
        (b"MM\x00", "exif_truncated"),
        (ms.exif_block(9, everything=False), "orientation_invalid"),
        (ms.exif_block(0, everything=False), "orientation_invalid"),
    ],
)
def test_unreadable_exif_is_removed_whole_and_the_upload_accepted(
    block: bytes, problem: str
) -> None:
    reference = ms.jpeg()  # Pillow itself refuses to open some of these originals
    original = ms.jpeg(extra_segments=[ms.jpeg_segment(0xE1, EXIF_PREFIX + block)])

    prepared = prepare(original, ImageFormat.JPEG)

    assert prepared.orientation is None
    assert prepared.metadata_problem == problem
    assert b"Exif" not in prepared.data
    assert pixels(prepared.data) == pixels(reference)


def test_orientation_with_the_wrong_type_is_unreadable() -> None:
    block = (
        b"MM\x00\x2a" + struct.pack(">IH", 8, 1) + struct.pack(">HHII", 0x0112, 4, 1, 6) + bytes(4)
    )
    assert read_orientation(block).problem == "orientation_invalid"


# ── signature and declared type ───────────────────────────────


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"GIF89a" + bytes(32),
        ms.encoded(ms.pattern((8, 8)), "GIF"),
        ms.encoded(ms.pattern((8, 8)), "BMP"),
        ms.encoded(ms.pattern((8, 8)), "TIFF"),
        b'<svg xmlns="http://www.w3.org/2000/svg"></svg>',
        b"<html><script>alert(1)</script></html>",
        b"RIFF\x10\x00\x00\x00WAVEfmt ",
    ],
    ids=["empty", "gif-header", "gif", "bmp", "tiff", "svg", "html", "wav"],
)
def test_other_content_is_unsupported(data: bytes) -> None:
    with pytest.raises(UnsupportedMediaTypeError):
        prepare(data, ImageFormat.PNG)


@pytest.mark.parametrize(
    ("actual", "declared"),
    [
        (ImageFormat.PNG, ImageFormat.JPEG),
        (ImageFormat.JPEG, ImageFormat.WEBP),
        (ImageFormat.WEBP, ImageFormat.PNG),
    ],
)
def test_content_must_match_the_declared_type(actual: ImageFormat, declared: ImageFormat) -> None:
    with pytest.raises(MediaTypeMismatchError):
        prepare(BUILDERS[actual](), declared)


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("image/jpeg", ImageFormat.JPEG),
        ("IMAGE/PNG", ImageFormat.PNG),
        ("image/webp; charset=binary", ImageFormat.WEBP),
        ("image/jpg", None),
        ("image/gif", None),
        ("application/octet-stream", None),
        ("multipart/form-data; boundary=x", None),
        ("", None),
        (None, None),
    ],
)
def test_declared_type_is_parsed_strictly(header: str | None, expected: ImageFormat | None) -> None:
    assert images.parse_declared_type(header) is expected


# ── malformed, truncated, animated ────────────────────────────


def _truncated(data: bytes) -> bytes:
    return data[: len(data) * 2 // 3]


def _bad_png_crc(data: bytes) -> bytes:
    position = data.index(b"IDAT") + 4
    return data[:position] + bytes([data[position] ^ 0xFF]) + data[position + 1 :]


def _corrupt_jpeg_scan(data: bytes) -> bytes:
    scan = data.index(b"\xff\xda")
    return data[: scan + 20] + b"\xff\x02" + data[scan + 22 :]


@pytest.mark.parametrize(
    ("image_format", "make"),
    [
        (ImageFormat.JPEG, lambda: _truncated(ms.jpeg())),
        (ImageFormat.JPEG, lambda: ms.jpeg()[:-2]),  # no EOI
        (ImageFormat.JPEG, lambda: b"\xff\xd8\xff\xe0\x00\x02\xff\xd9"),  # no frame
        (ImageFormat.JPEG, lambda: b"\xff\xd8\xff\xe0\xff\xff"),  # length past the end
        (ImageFormat.JPEG, lambda: ms.jpeg().replace(b"\xff\xc0", b"\xff\xc0\x00\x08\x00\x00", 1)),
        (ImageFormat.JPEG, lambda: ms.jpeg()[:2] + b"\xff\x01" + ms.jpeg()[2:]),  # TEM marker
        (ImageFormat.PNG, lambda: _truncated(ms.png())),
        (ImageFormat.PNG, lambda: _bad_png_crc(ms.png())),
        (ImageFormat.PNG, lambda: ms.png()[:8] + ms.png_chunk(b"IEND", b"")),  # no header
        (ImageFormat.PNG, lambda: ms.png_claiming(64, 64, data_bytes=100)),  # data too short
        (ImageFormat.PNG, lambda: ms.insert_png_chunks(ms.png(), [ms.png_chunk(b"ABCD", b"x")])),
        (ImageFormat.WEBP, lambda: _truncated(ms.webp())),
        (ImageFormat.WEBP, lambda: ms.webp()[:12] + b"JUNK" + bytes(8)),
        (ImageFormat.WEBP, lambda: b"RIFF" + struct.pack("<I", 4) + b"WEBP"),
    ],
    ids=[
        "jpeg-truncated",
        "jpeg-no-eoi",
        "jpeg-no-frame",
        "jpeg-bad-length",
        "jpeg-bad-frame",
        "jpeg-tem-marker",
        "png-truncated",
        "png-bad-crc",
        "png-no-header",
        "png-short-data",
        "png-unknown-critical-chunk",
        "webp-truncated",
        "webp-unknown-first-chunk",
        "webp-empty",
    ],
)
def test_corrupt_images_are_rejected(image_format: ImageFormat, make: Callable[[], bytes]) -> None:
    with pytest.raises(ImageInvalidError):
        prepare(make(), image_format)


def test_animated_png_is_unsupported() -> None:
    frames = [ms.pattern((8, 8)), ms.pattern((8, 8)).rotate(90)]
    data = ms.encoded(frames[0], "PNG", save_all=True, append_images=frames[1:])

    with pytest.raises(ImageInvalidError) as caught:
        prepare(data, ImageFormat.PNG)
    assert caught.value.reason == "png_animated"


def test_animated_webp_is_unsupported() -> None:
    frames = [ms.pattern((8, 8)), ms.pattern((8, 8)).rotate(90)]
    data = ms.encoded(frames[0], "WEBP", save_all=True, append_images=frames[1:])

    with pytest.raises(ImageInvalidError) as caught:
        prepare(data, ImageFormat.WEBP)
    assert caught.value.reason == "webp_animated"


def test_polyglot_trailers_are_dropped() -> None:
    html = b"<html><script>alert(1)</script></html>"
    for image_format, data in (
        (ImageFormat.JPEG, ms.jpeg() + html),
        (ImageFormat.PNG, ms.png() + html),
        (ImageFormat.WEBP, ms.webp() + html),
    ):
        assert html not in prepare(data, image_format).data


# ── pixel limit and decompression bombs ───────────────────────


@pytest.mark.parametrize(
    ("image_format", "data"),
    [
        (ImageFormat.PNG, ms.png_claiming(100_000, 100_000)),
        (ImageFormat.PNG, ms.png_claiming(2**31 - 1, 2**31 - 1)),
        (
            ImageFormat.JPEG,
            ms.jpeg(size=(8, 8)).replace(b"\x00\x08\x00\x08", b"\xff\xff\xff\xff", 1),
        ),
        (ImageFormat.WEBP, ms.webp_claiming(16_384, 16_384)),
    ],
    ids=["png-100k-square", "png-max", "jpeg-65535-square", "webp-16k-square"],
)
def test_decompression_bombs_are_refused_before_decoding(
    image_format: ImageFormat, data: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_decoding(*args: object, **kwargs: object) -> Image.Image:
        raise AssertionError("the decoder must not be reached")

    monkeypatch.setattr(Image, "open", no_decoding)
    with pytest.raises(TooManyPixelsError):
        prepare(data, image_format)


def test_pixel_limit_boundary() -> None:
    at_limit = ms.encoded(Image.new("1", (100, 100)), "PNG")
    over_limit = ms.encoded(Image.new("1", (101, 100)), "PNG")

    assert prepare(at_limit, ImageFormat.PNG, max_pixels=10_000).width == 100
    with pytest.raises(TooManyPixelsError) as caught:
        prepare(over_limit, ImageFormat.PNG, max_pixels=10_000)
    assert caught.value.message == "The image has more than 10,000 pixels."


def test_the_decoder_only_sees_the_detected_format(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []
    real_open = Image.open

    def spy(
        fp: io.BytesIO, mode: Literal["r"] = "r", formats: list[str] | None = None
    ) -> Image.Image:
        seen.append(formats)
        return real_open(fp, mode, formats)

    monkeypatch.setattr(Image, "open", spy)
    prepare(ms.png(), ImageFormat.PNG)

    assert seen == [["PNG"]]
