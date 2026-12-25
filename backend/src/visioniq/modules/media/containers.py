"""Container-level metadata removal for JPEG, PNG and WebP (ADR-0012, point 6).

Each function parses one container strictly and rebuilds it from an **allow-list**: the image
data and the structures needed to decode it are copied byte for byte, so the pixels are never
re-encoded; anything not listed is dropped. Data after the end of the image (``EOI``, ``IEND``,
the RIFF size) is dropped too.

Kept, besides the image data:

- colour: the ICC profile (JPEG ``APP2 ICC_PROFILE``, PNG ``iCCP``, WebP ``ICCP``), PNG
  ``sRGB``/``gAMA``/``cHRM``/``cICP``, and JPEG's ``APP14 Adobe`` (colour transform);
- the JFIF header (``APP0``), with any embedded thumbnail removed; PNG ``PLTE`` and ``tRNS``;
- the EXIF orientation, re-written as the only tag of a minimal block (:mod:`.exif`).

Removed: every other EXIF tag (GPS, times, camera, serial numbers, thumbnail), XMP, IPTC and
Photoshop data, comments, PNG text and time chunks, MPF and other ``APPn`` segments, and unknown
ancillary chunks.

Structural errors raise :class:`MalformedImageError`; a well-formed file using a feature that is
not supported (animation, several frames) raises :class:`UnsupportedImageError`. The reason is a
short code for logs; it never contains image data.
"""

import struct
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

from visioniq.modules.media.exif import (
    EXIF_PREFIX,
    OrientationReading,
    orientation_block,
    read_orientation,
)


class MalformedImageError(ValueError):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class UnsupportedImageError(MalformedImageError):
    """Well-formed, but uses a feature VisionIQ does not accept (for example animation)."""


@dataclass(frozen=True, slots=True)
class CleanedContainer:
    data: bytes
    width: int  # as stored, before the orientation is applied
    height: int
    orientation: OrientationReading


def _no_orientation() -> OrientationReading:
    return OrientationReading(None)


def _orientation_of(block: bytes | None) -> OrientationReading:
    return read_orientation(block) if block is not None else _no_orientation()


# ── JPEG ──────────────────────────────────────────────────────

_SOI: Final = b"\xff\xd8"
_EOI: Final = 0xD9
_SOS: Final = 0xDA
_APP0: Final = 0xE0
_APP1: Final = 0xE1
_APP2: Final = 0xE2
_APP14: Final = 0xEE
_FRAME_MARKERS: Final = frozenset(
    {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
)
# Tables and other structures a decoder needs: DHT, DAC, DQT, DNL, DRI, DHP, EXP.
_JPEG_STRUCTURE: Final = frozenset({0xC4, 0xCC, 0xDB, 0xDC, 0xDD, 0xDE, 0xDF})
_STANDALONE: Final = frozenset({0x01, *range(0xD0, 0xD8)})  # TEM and RST0-7 carry no length
_JFIF: Final = b"JFIF\x00"
_JFIF_HEADER_BYTES: Final = 14  # identifier, version, units, densities, thumbnail size
_ICC_PROFILE: Final = b"ICC_PROFILE\x00"
_ADOBE: Final = b"Adobe"


def _jpeg_segment(marker: int, payload: bytes) -> bytes:
    return bytes((0xFF, marker)) + struct.pack(">H", len(payload) + 2) + payload


def _entropy_end(data: bytes, start: int) -> int:
    """Index of the marker that ends the entropy-coded data starting at ``start``. Stuffed
    bytes (``FF 00``), restart markers and fill bytes belong to the data."""
    position = start
    while True:
        position = data.find(b"\xff", position)
        if position < 0 or position + 1 >= len(data):
            raise MalformedImageError("jpeg_truncated")
        following = data[position + 1]
        if following == 0xFF:
            position += 1
        elif following == 0x00 or 0xD0 <= following <= 0xD7:
            position += 2
        else:
            return position


def clean_jpeg(data: bytes) -> CleanedContainer:
    if not data.startswith(_SOI + b"\xff"):
        raise MalformedImageError("jpeg_signature")
    out: list[bytes] = [_SOI]
    exif_position = 1  # after SOI, or after the JFIF header when there is one
    exif: bytes | None = None
    size: tuple[int, int] | None = None
    jfif_seen = scan_seen = False
    position, end = 2, len(data)
    while True:
        if position >= end or data[position] != 0xFF:
            raise MalformedImageError("jpeg_marker_expected")
        while position < end and data[position] == 0xFF:
            position += 1
        if position >= end:
            raise MalformedImageError("jpeg_truncated")
        marker = data[position]
        position += 1
        if marker == _EOI:
            out.append(b"\xff\xd9")
            break
        if marker in _STANDALONE:
            out.append(bytes((0xFF, marker)))
            continue
        if marker in (0x00, 0xD8):
            raise MalformedImageError("jpeg_marker_invalid")
        if position + 2 > end:
            raise MalformedImageError("jpeg_truncated")
        length = int.from_bytes(data[position : position + 2], "big")
        if length < 2 or position + length > end:
            raise MalformedImageError("jpeg_segment_length")
        payload = data[position + 2 : position + length]
        position += length
        segment = _jpeg_segment(marker, payload)

        if marker in _FRAME_MARKERS:
            if size is not None:
                raise UnsupportedImageError("jpeg_multiple_frames")
            if len(payload) < 6:
                raise MalformedImageError("jpeg_frame_header")
            height, width = struct.unpack(">HH", payload[1:5])
            if width == 0 or height == 0:
                raise UnsupportedImageError("jpeg_dimensions_deferred")
            size = (width, height)
            out.append(segment)
        elif marker == _SOS:
            if size is None:
                raise MalformedImageError("jpeg_scan_before_frame")
            scan_seen = True
            out.append(segment)
            scan_end = _entropy_end(data, position)
            out.append(data[position:scan_end])
            position = scan_end
        elif marker == _APP0:
            if not jfif_seen and payload.startswith(_JFIF) and len(payload) >= _JFIF_HEADER_BYTES:
                # Keep the header; drop the optional thumbnail (it can show the uncropped photo).
                header = payload[: _JFIF_HEADER_BYTES - 2] + b"\x00\x00"
                out.append(_jpeg_segment(_APP0, header))
                exif_position = len(out)
                jfif_seen = True
        elif marker == _APP1:
            if exif is None and payload.startswith(EXIF_PREFIX):
                exif = payload
        elif marker == _APP2:
            if payload.startswith(_ICC_PROFILE):
                out.append(segment)
        elif marker == _APP14:
            if payload.startswith(_ADOBE):
                out.append(segment)
        elif marker in _JPEG_STRUCTURE:
            out.append(segment)
        # Everything else (APP1 XMP, APP3-APP13, APP15, COM, reserved markers) is dropped.

    if size is None or not scan_seen:
        raise MalformedImageError("jpeg_no_image_data")
    orientation = _orientation_of(exif)
    if orientation.value is not None:
        block = EXIF_PREFIX + orientation_block(orientation.value)
        out.insert(exif_position, _jpeg_segment(_APP1, block))
    return CleanedContainer(b"".join(out), size[0], size[1], orientation)


# ── PNG ───────────────────────────────────────────────────────

PNG_SIGNATURE: Final = b"\x89PNG\r\n\x1a\n"
_PNG_KEPT: Final = frozenset(
    {b"IHDR", b"PLTE", b"tRNS", b"IDAT", b"IEND", b"iCCP", b"sRGB", b"gAMA", b"cHRM", b"cICP"}
)
_PNG_MAX_VALUE: Final = 2**31 - 1


def _png_chunk(kind: bytes, body: bytes) -> bytes:
    crc = zlib.crc32(body, zlib.crc32(kind))
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)


def _is_chunk_type(kind: bytes) -> bool:
    return all(0x41 <= byte <= 0x5A or 0x61 <= byte <= 0x7A for byte in kind)


def clean_png(data: bytes) -> CleanedContainer:
    if not data.startswith(PNG_SIGNATURE):
        raise MalformedImageError("png_signature")
    out: list[bytes] = [PNG_SIGNATURE]
    exif: bytes | None = None
    exif_position: int | None = None  # before the first IDAT
    size: tuple[int, int] | None = None
    position, end = len(PNG_SIGNATURE), len(data)
    while True:
        if position + 12 > end:
            raise MalformedImageError("png_truncated")
        (length,) = struct.unpack(">I", data[position : position + 4])
        kind = data[position + 4 : position + 8]
        body_end = position + 8 + length
        if length > _PNG_MAX_VALUE or body_end + 4 > end:
            raise MalformedImageError("png_chunk_length")
        if not _is_chunk_type(kind):
            raise MalformedImageError("png_chunk_type")
        body = data[position + 8 : body_end]
        (crc,) = struct.unpack(">I", data[body_end : body_end + 4])
        if zlib.crc32(body, zlib.crc32(kind)) != crc:
            raise MalformedImageError("png_chunk_crc")
        chunk = data[position : body_end + 4]
        position = body_end + 4

        if size is None:
            if kind != b"IHDR" or length != 13:
                raise MalformedImageError("png_header")
            width, height = struct.unpack(">II", body[:8])
            if not 0 < width <= _PNG_MAX_VALUE or not 0 < height <= _PNG_MAX_VALUE:
                raise MalformedImageError("png_dimensions")
            size = (width, height)
            out.append(chunk)
            continue
        if kind == b"IHDR":
            raise MalformedImageError("png_header_repeated")
        if kind == b"acTL":
            raise UnsupportedImageError("png_animated")
        if kind == b"eXIf":
            if exif is None:
                exif = body
            continue
        if kind == b"IDAT" and exif_position is None:
            exif_position = len(out)
        if kind in _PNG_KEPT:
            out.append(chunk)
        elif not kind[0] & 0x20:  # an unknown critical chunk: decoders must not ignore it
            raise UnsupportedImageError("png_critical_chunk_unknown")
        if kind == b"IEND":
            break

    if size is None or exif_position is None:
        raise MalformedImageError("png_no_image_data")
    orientation = _orientation_of(exif)
    if orientation.value is not None:
        out.insert(exif_position, _png_chunk(b"eXIf", orientation_block(orientation.value)))
    return CleanedContainer(b"".join(out), size[0], size[1], orientation)


# ── WebP ──────────────────────────────────────────────────────

_VP8: Final = b"VP8 "
_VP8L: Final = b"VP8L"
_VP8X: Final = b"VP8X"
_WEBP_IMAGE: Final = frozenset({_VP8, _VP8L})
_WEBP_KEPT: Final = frozenset({b"ICCP", b"ALPH", _VP8, _VP8L})
_VP8X_ICC: Final = 0x20
_VP8X_ALPHA: Final = 0x10
_VP8X_EXIF: Final = 0x08
_VP8X_ANIMATION: Final = 0x02


def _webp_chunk(kind: bytes, body: bytes) -> bytes:
    padding = b"\x00" if len(body) % 2 else b""
    return kind + struct.pack("<I", len(body)) + body + padding


def _webp_frame_size(kind: bytes, body: bytes) -> tuple[int, int]:
    """Dimensions from a ``VP8 `` key frame or a ``VP8L`` header."""
    if kind == _VP8:
        if len(body) < 10 or body[0] & 0x01 or body[3:6] != b"\x9d\x01\x2a":
            raise MalformedImageError("webp_vp8_header")
        width, height = struct.unpack("<HH", body[6:10])
        return width & 0x3FFF, height & 0x3FFF
    if len(body) < 5 or body[0] != 0x2F:
        raise MalformedImageError("webp_vp8l_header")
    (bits,) = struct.unpack("<I", body[1:5])
    if bits >> 29:
        raise MalformedImageError("webp_vp8l_version")
    return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1


def _webp_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        raise MalformedImageError("webp_signature")
    (riff_size,) = struct.unpack("<I", data[4:8])
    end = 8 + riff_size
    if riff_size < 4 or end > len(data):
        raise MalformedImageError("webp_riff_size")
    chunks: list[tuple[bytes, bytes]] = []
    position = 12
    while position < end:
        if position + 8 > end:
            raise MalformedImageError("webp_truncated")
        kind = data[position : position + 4]
        (length,) = struct.unpack("<I", data[position + 4 : position + 8])
        body_end = position + 8 + length
        if body_end > end:
            raise MalformedImageError("webp_chunk_length")
        chunks.append((kind, data[position + 8 : body_end]))
        position = body_end + (length % 2)
    if not chunks:
        raise MalformedImageError("webp_no_image_data")
    return chunks


def clean_webp(data: bytes) -> CleanedContainer:
    chunks = _webp_chunks(data)
    first_kind, first_body = chunks[0]
    orientation = _no_orientation()
    if first_kind in _WEBP_IMAGE:  # simple format: one image chunk, nothing else is read
        width, height = _webp_frame_size(first_kind, first_body)
        kept = [chunks[0]]
    elif first_kind == _VP8X:
        if len(first_body) != 10:
            raise MalformedImageError("webp_vp8x_header")
        flags = first_body[0]
        if flags & _VP8X_ANIMATION:
            raise UnsupportedImageError("webp_animated")
        width = int.from_bytes(first_body[4:7], "little") + 1
        height = int.from_bytes(first_body[7:10], "little") + 1
        exif: bytes | None = None
        body_chunks: list[tuple[bytes, bytes]] = []
        for kind, body in chunks[1:]:
            if kind in (b"ANIM", b"ANMF"):
                raise UnsupportedImageError("webp_animated")
            if kind == b"EXIF":
                exif = body if exif is None else exif
            elif kind in _WEBP_KEPT:
                body_chunks.append((kind, body))
            # XMP and unknown chunks are dropped.
        images = [(kind, body) for kind, body in body_chunks if kind in _WEBP_IMAGE]
        if len(images) != 1:
            raise MalformedImageError("webp_image_chunks")
        _webp_frame_size(*images[0])  # validates the frame header
        orientation = _orientation_of(exif)
        new_flags = flags & _VP8X_ALPHA
        if any(kind == b"ICCP" for kind, _ in body_chunks):
            new_flags |= _VP8X_ICC
        if orientation.value is not None:
            new_flags |= _VP8X_EXIF
            body_chunks.append((b"EXIF", orientation_block(orientation.value)))
        kept = [(_VP8X, bytes((new_flags,)) + first_body[1:]), *body_chunks]
    else:
        raise MalformedImageError("webp_first_chunk")

    if width == 0 or height == 0:
        raise MalformedImageError("webp_dimensions")
    payload = b"WEBP" + b"".join(_webp_chunk(kind, body) for kind, body in kept)
    return CleanedContainer(
        b"RIFF" + struct.pack("<I", len(payload)) + payload, width, height, orientation
    )


Cleaner = Callable[[bytes], CleanedContainer]
