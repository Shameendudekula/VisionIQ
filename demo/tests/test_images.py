import io
import struct
import zlib

import pytest
from PIL import Image
from visioniq_demo import images


def encode(image: Image.Image, fmt: str, **options: object) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, fmt, **options)
    return buffer.getvalue()


def png_chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def test_every_sample_decodes(sample_bytes: dict[str, bytes]) -> None:
    assert len(sample_bytes) == 4
    for data in sample_bytes.values():
        decoded = images.load_image(data)
        assert decoded.format == "JPEG"
        assert decoded.image.mode == "RGB"
        assert max(decoded.image.size) <= images.MAX_EDGE


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_accepted_formats_decode_to_rgb(fmt: str) -> None:
    if fmt == "PNG":
        source = Image.new("RGBA", (64, 48), (10, 200, 120, 255))
    else:
        source = Image.new("RGB", (64, 48), (10, 200, 120))
    decoded = images.load_image(encode(source, fmt))
    assert decoded.format == fmt
    assert decoded.image.mode == "RGB"
    assert decoded.image.size == (64, 48)
    assert not decoded.reduced


def test_empty_file_is_rejected() -> None:
    with pytest.raises(images.RejectedImageError) as caught:
        images.load_image(b"")
    assert caught.value.reason == "empty"


def test_size_limit_is_checked_before_parsing() -> None:
    data = b"\xff\xd8\xff" + b"\0" * images.MAX_UPLOAD_BYTES
    with pytest.raises(images.RejectedImageError) as caught:
        images.load_image(data)
    assert caught.value.reason == "too_large"


@pytest.mark.parametrize(
    "data",
    [
        encode(Image.new("RGB", (8, 8)), "GIF"),
        encode(Image.new("RGB", (8, 8)), "BMP"),
        encode(Image.new("RGB", (8, 8)), "TIFF"),
        b"%PDF-1.7\n",
        b"<svg xmlns='http://www.w3.org/2000/svg'/>",
        b"#!/bin/sh\necho hi\n",
    ],
    ids=["gif", "bmp", "tiff", "pdf", "svg", "script"],
)
def test_unsupported_content_is_rejected_regardless_of_name(data: bytes) -> None:
    with pytest.raises(images.RejectedImageError) as caught:
        images.load_image(data)
    assert caught.value.reason == "unsupported_type"
    assert "JPEG, PNG and WebP" in caught.value.message


def test_truncated_jpeg_is_rejected() -> None:
    data = encode(Image.new("RGB", (200, 200), "red"), "JPEG")
    with pytest.raises(images.RejectedImageError) as caught:
        images.load_image(data[: len(data) // 2])
    assert caught.value.message == images.CORRUPT


def test_decompression_bomb_is_refused_from_the_header() -> None:
    # A tiny PNG whose header claims 20000 x 20000 pixels (400 million): it must be refused
    # from the parsed header, before any pixel is decoded.
    header = struct.pack(">IIBBBBB", 20_000, 20_000, 8, 2, 0, 0, 0)
    data = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", header)
        + png_chunk(b"IDAT", zlib.compress(b"\0" * 64))
        + png_chunk(b"IEND", b"")
    )
    assert len(data) < 200
    with pytest.raises(images.RejectedImageError) as caught:
        images.load_image(data)
    assert caught.value.reason == "too_many_pixels"


def test_pixel_limit_applies_to_real_images() -> None:
    edge = int(images.MAX_PIXELS**0.5) + 10
    data = encode(Image.new("L", (edge, edge)), "PNG", optimize=True)
    with pytest.raises(images.RejectedImageError) as caught:
        images.load_image(data)
    assert caught.value.reason == "too_many_pixels"


def test_animation_is_rejected() -> None:
    frames = [Image.new("RGB", (16, 16), colour) for colour in ("red", "blue")]
    buffer = io.BytesIO()
    frames[0].save(buffer, "WEBP", save_all=True, append_images=frames[1:], duration=100)
    with pytest.raises(images.RejectedImageError) as caught:
        images.load_image(buffer.getvalue())
    assert caught.value.message == images.UNSUPPORTED


def test_exif_orientation_is_applied() -> None:
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise for display
    data = encode(Image.new("RGB", (60, 20), "white"), "JPEG", exif=exif.tobytes())
    decoded = images.load_image(data)
    assert decoded.image.size == (20, 60)


def test_large_images_are_reduced_without_distortion() -> None:
    data = encode(Image.new("RGB", (4000, 2000), "gray"), "JPEG", quality=70)
    decoded = images.load_image(data)
    assert decoded.image.size == (images.MAX_EDGE, images.MAX_EDGE // 2)
    assert decoded.original_size == (4000, 2000)
    assert decoded.reduced


def test_rejection_messages_never_echo_content() -> None:
    secret = b"#!/bin/sh token=abc123"
    with pytest.raises(images.RejectedImageError) as caught:
        images.load_image(secret)
    assert "abc123" not in caught.value.message
