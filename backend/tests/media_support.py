"""Synthetic test images for the media tests: no real photos or user data.

Every piece of metadata that must be removed carries a distinctive marker (``VIQ-...-MARKER``),
so a test can check the stored bytes contain none of them. EXIF blocks are built by hand
(:func:`exif_block`) so they can hold a GPS directory and a thumbnail (IFD1), which Pillow cannot
write.
"""

import io
import struct
import zlib
from collections.abc import Sequence
from typing import Final

from PIL import Image, ImageCms, PngImagePlugin

MARKERS: Final = {
    "make": b"VIQ-MAKE-MARKER",
    "model": b"VIQ-MODEL-MARKER",
    "software": b"VIQ-SOFTWARE-MARKER",
    "artist": b"VIQ-ARTIST-MARKER",
    "datetime": b"2001:02:03 04:05:06",
    "gps": b"VIQ-GPS-MARKER",
    "thumbnail": b"VIQ-THUMB-MARKER",
    "xmp": b"VIQ-XMP-MARKER",
    "comment": b"VIQ-COMMENT-MARKER",
    "iptc": b"VIQ-IPTC-MARKER",
    "text": b"VIQ-TEXT-MARKER",
    "ztext": b"VIQ-ZTEXT-MARKER",
    "unknown": b"VIQ-UNKNOWN-MARKER",
    "trailing": b"VIQ-TRAILING-MARKER",
    "jfif_thumbnail": b"VIQ-JFIF-THUMB",
    "mpf": b"VIQ-MPF-MARKER",
}

# ── pixels ────────────────────────────────────────────────────


def pattern(size: tuple[int, int] = (48, 32), mode: str = "RGB") -> Image.Image:
    """An asymmetric pattern, so a wrong rotation or flip changes the pixels."""
    width, height = size
    bands = len(mode) if mode in ("RGB", "RGBA", "CMYK") else 1
    data = bytearray()
    for y in range(height):
        for x in range(width):
            values = ((x * 37 + y * 11) % 256, (x * 5) % 256, (y * 9) % 256, (x + y) % 256)
            data.extend(values[:bands])
    return Image.frombytes(mode if mode != "1" else "L", size, bytes(data)).convert(mode)


def srgb_profile() -> bytes:
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
    return bytes(profile.tobytes())


def large_icc_profile() -> bytes:
    """Too big for one JPEG segment (65,519 bytes), so it is split across several APP2s."""
    header = struct.pack(">I", 150_000) + b"VIQ " + bytes(120)
    return header + bytes((index * 7) % 256 for index in range(150_000 - len(header)))


# ── EXIF ──────────────────────────────────────────────────────

_ASCII, _SHORT, _LONG, _RATIONAL, _UNDEFINED = 2, 3, 4, 5, 7


def _ifd(
    order: str, entries: Sequence[tuple[int, int, int, bytes]], start: int, next_ifd: int
) -> bytes:
    data_start = start + 2 + 12 * len(entries) + 4
    head = struct.pack(f"{order}H", len(entries))
    extra = b""
    for tag, kind, count, value in sorted(entries):
        if len(value) <= 4:
            field = value.ljust(4, b"\x00")
        else:
            field = struct.pack(f"{order}I", data_start + len(extra))
            extra += value + (b"\x00" if len(value) % 2 else b"")
        head += struct.pack(f"{order}HHI", tag, kind, count) + field
    return head + struct.pack(f"{order}I", next_ifd) + extra


def _ascii(text: bytes) -> tuple[int, int, bytes]:
    return _ASCII, len(text) + 1, text + b"\x00"


def exif_block(
    orientation: int | None = None,
    *,
    byte_order: str = "MM",
    everything: bool = True,
    thumbnail: bytes | None = None,
) -> bytes:
    """A TIFF/EXIF structure (no ``Exif\\0\\0`` prefix). With ``everything``: camera make and
    model, software, artist, a date, a GPS directory and an IFD1 thumbnail, all marked."""
    order = ">" if byte_order == "MM" else "<"
    ifd0: list[tuple[int, int, int, bytes]] = []
    if orientation is not None:
        ifd0.append((0x0112, _SHORT, 1, struct.pack(f"{order}H", orientation)))
    if not everything:
        body = _ifd(order, ifd0, 8, 0)
        return byte_order.encode() + struct.pack(f"{order}HI", 42, 8) + body

    for tag, text in (
        (0x010F, MARKERS["make"]),
        (0x0110, MARKERS["model"]),
        (0x0131, MARKERS["software"]),
        (0x0132, MARKERS["datetime"]),
        (0x013B, MARKERS["artist"]),
    ):
        ifd0.append((tag, *_ascii(text)))
    gps_pointer = (0x8825, _LONG, 1, b"\x00" * 4)
    ifd0_size = len(_ifd(order, [*ifd0, gps_pointer], 8, 0))
    gps_start = 8 + ifd0_size
    gps_entries = [
        (0x0001, *_ascii(b"N")),
        (0x0002, _RATIONAL, 3, struct.pack(f"{order}6I", 48, 1, 51, 1, 30, 1)),
        (0x001C, _UNDEFINED, len(MARKERS["gps"]), MARKERS["gps"]),
    ]
    gps_size = len(_ifd(order, gps_entries, gps_start, 0))
    ifd1_start = gps_start + gps_size
    thumb = thumbnail or (
        b"\xff\xd8\xff\xfe" + struct.pack(">H", 18) + MARKERS["thumbnail"] + b"\x00\xff\xd9"
    )
    ifd1_entries = [
        (0x0201, _LONG, 1, b"\x00" * 4),
        (0x0202, _LONG, 1, struct.pack(f"{order}I", len(thumb))),
    ]
    ifd1_size = len(_ifd(order, ifd1_entries, ifd1_start, 0))
    thumb_start = ifd1_start + ifd1_size
    ifd1_entries[0] = (0x0201, _LONG, 1, struct.pack(f"{order}I", thumb_start))

    ifd0_full = _ifd(
        order, [*ifd0, (0x8825, _LONG, 1, struct.pack(f"{order}I", gps_start))], 8, ifd1_start
    )
    gps = _ifd(order, gps_entries, gps_start, 0)
    ifd1 = _ifd(order, ifd1_entries, ifd1_start, 0)
    return byte_order.encode() + struct.pack(f"{order}HI", 42, 8) + ifd0_full + gps + ifd1 + thumb


# ── JPEG ──────────────────────────────────────────────────────


def jpeg_segment(marker: int, payload: bytes) -> bytes:
    return bytes((0xFF, marker)) + struct.pack(">H", len(payload) + 2) + payload


def jpeg(
    *,
    size: tuple[int, int] = (48, 32),
    mode: str = "RGB",
    exif: bytes | None = None,
    icc: bytes | None = None,
    extra_segments: Sequence[bytes] = (),
    trailing: bytes = b"",
    progressive: bool = False,
    image: Image.Image | None = None,
) -> bytes:
    buffer = io.BytesIO()
    options: dict[str, object] = {"quality": 90, "progressive": progressive}
    if exif is not None:
        options["exif"] = b"Exif\x00\x00" + exif
    if icc is not None:
        options["icc_profile"] = icc
    (image or pattern(size, mode)).save(buffer, "JPEG", **options)
    data = buffer.getvalue()
    return data[:2] + b"".join(extra_segments) + data[2:] + trailing


def jpeg_metadata_segments() -> list[bytes]:
    """Removable JPEG segments: JFIF with a thumbnail, JFXX, XMP, IPTC, MPF, a comment."""
    jfif_thumbnail = MARKERS["jfif_thumbnail"].ljust(12, b"!")  # 2 x 2 RGB thumbnail
    return [
        jpeg_segment(0xE0, b"JFIF\x00\x01\x02\x00\x00\x01\x00\x01\x02\x02" + jfif_thumbnail),
        jpeg_segment(0xE0, b"JFXX\x00\x13" + MARKERS["jfif_thumbnail"]),
        jpeg_segment(
            0xE1, b"http://ns.adobe.com/xap/1.0/\x00<x:xmpmeta>" + MARKERS["xmp"] + b"</x:xmpmeta>"
        ),
        jpeg_segment(0xED, b"Photoshop 3.0\x008BIM\x04\x04\x00\x00" + MARKERS["iptc"]),
        jpeg_segment(0xE2, b"MPF\x00" + MARKERS["mpf"]),
        jpeg_segment(0xE5, MARKERS["unknown"]),
        jpeg_segment(0xFE, MARKERS["comment"]),
    ]


def jpeg_segments(data: bytes) -> list[tuple[int, bytes]]:
    """(marker, payload) for every marker segment before the first scan."""
    found, position = [], 2
    while position < len(data):
        marker = data[position + 1]
        length = struct.unpack(">H", data[position + 2 : position + 4])[0]
        found.append((marker, data[position + 4 : position + 2 + length]))
        if marker == 0xDA:
            break
        position += 2 + length
    return found


# ── PNG ───────────────────────────────────────────────────────


def png_chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    found, position = [], 8
    while position < len(data):
        length = struct.unpack(">I", data[position : position + 4])[0]
        kind = data[position + 4 : position + 8]
        found.append((kind, data[position + 8 : position + 8 + length]))
        position += 12 + length
        if kind == b"IEND":
            break
    return found


def insert_png_chunks(data: bytes, chunks: Sequence[bytes], *, before: bytes = b"IDAT") -> bytes:
    position = 8
    while True:
        length = struct.unpack(">I", data[position : position + 4])[0]
        if data[position + 4 : position + 8] == before:
            return data[:position] + b"".join(chunks) + data[position:]
        position += 12 + length


def png(
    *,
    size: tuple[int, int] = (48, 32),
    mode: str = "RGB",
    exif: bytes | None = None,
    icc: bytes | None = None,
    image: Image.Image | None = None,
    text: bool = False,
) -> bytes:
    buffer = io.BytesIO()
    options: dict[str, object] = {}
    if exif is not None:
        options["exif"] = exif
    if icc is not None:
        options["icc_profile"] = icc
    if text:
        info = PngImagePlugin.PngInfo()
        info.add_text("Comment", MARKERS["text"].decode())
        info.add_text("Description", MARKERS["ztext"].decode(), zip=True)
        info.add_itxt("XML:com.adobe.xmp", "<x:xmpmeta>" + MARKERS["xmp"].decode() + "</x:xmpmeta>")
        info.add(b"tIME", b"\x07\xd1\x02\x03\x04\x05\x06")
        info.add(b"prVt", MARKERS["unknown"])
        options["pnginfo"] = info
    (image or pattern(size, mode)).save(buffer, "PNG", **options)
    return buffer.getvalue()


def png_padded_to(size_bytes: int) -> bytes:
    """A valid PNG of exactly ``size_bytes``, padded with a private ancillary chunk."""
    base = png(size=(16, 16))
    padding = size_bytes - len(base) - 12
    assert padding >= 0
    return insert_png_chunks(base, [png_chunk(b"vpAd", b"\x00" * padding)], before=b"IEND")


def png_claiming(width: int, height: int, *, data_bytes: int = 1024) -> bytes:
    """A greyscale PNG header claiming ``width`` x ``height`` with ``data_bytes`` of zeros as its
    image data: with large dimensions, a decompression bomb that must be refused from its header
    alone; with too few bytes, a truncated image."""
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    idat = zlib.compress(b"\x00" * data_bytes)
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", header)
        + png_chunk(b"IDAT", idat)
        + png_chunk(b"IEND", b"")
    )


# ── WebP ──────────────────────────────────────────────────────


def webp(
    *,
    size: tuple[int, int] = (48, 32),
    mode: str = "RGB",
    exif: bytes | None = None,
    icc: bytes | None = None,
    xmp: bytes | None = None,
    lossless: bool = True,
    image: Image.Image | None = None,
) -> bytes:
    buffer = io.BytesIO()
    options: dict[str, object] = {"lossless": lossless, "quality": 90}
    if exif is not None:
        options["exif"] = exif
    if icc is not None:
        options["icc_profile"] = icc
    if xmp is not None:
        options["xmp"] = xmp
    (image or pattern(size, mode)).save(buffer, "WEBP", **options)
    return buffer.getvalue()


def webp_claiming(width: int, height: int) -> bytes:
    """A lossless WebP whose header claims ``width`` x ``height`` (at most 16384 each)."""
    bits = (width - 1) | ((height - 1) << 14)
    body = b"\x2f" + struct.pack("<I", bits) + bytes(16)
    payload = b"WEBP" + b"VP8L" + struct.pack("<I", len(body)) + body
    return b"RIFF" + struct.pack("<I", len(payload)) + payload


def webp_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    found, position = [], 12
    end = 8 + struct.unpack("<I", data[4:8])[0]
    while position < end:
        kind = data[position : position + 4]
        length = struct.unpack("<I", data[position + 4 : position + 8])[0]
        found.append((kind, data[position + 8 : position + 8 + length]))
        position += 8 + length + (length % 2)
    return found


def webp_with_extra_chunk(data: bytes, kind: bytes, body: bytes, *, trailing: bytes = b"") -> bytes:
    chunk = kind + struct.pack("<I", len(body)) + body + (b"\x00" if len(body) % 2 else b"")
    payload = data[8:] + chunk
    return b"RIFF" + struct.pack("<I", len(payload)) + payload + trailing


# ── other formats ─────────────────────────────────────────────


def encoded(image: Image.Image, image_format: str, **options: object) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, image_format, **options)
    return buffer.getvalue()


def decoded(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    image.load()
    return image
