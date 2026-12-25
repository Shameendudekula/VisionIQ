"""The EXIF orientation tag (ADR-0012, point 6).

Of an uploaded image's EXIF block only the ``Orientation`` tag (0x0112) is kept. It is read here
with a small, strict parser of the first image file directory (IFD0) and written back as the only
tag of a minimal block. Nothing else in the block (GPS, dates, camera and serial numbers, the
embedded thumbnail, maker notes) is ever copied.

If the block cannot be parsed safely, it is dropped whole and the orientation is unknown
(``None``); the reason code is returned so the caller can log it.
"""

import struct
from dataclasses import dataclass
from typing import Final

ORIENTATION_TAG: Final = 0x0112
EXIF_PREFIX: Final = b"Exif\x00\x00"  # JPEG APP1 (some PNG/WebP writers add it too)
_SHORT: Final = 3
_TIFF_HEADER_BYTES: Final = 8
_IFD_ENTRY_BYTES: Final = 12


@dataclass(frozen=True, slots=True)
class OrientationReading:
    """``value`` is 1-8, or ``None`` when absent or unreadable; ``problem`` is a reason code
    when the block was unreadable."""

    value: int | None
    problem: str | None = None


def read_orientation(block: bytes) -> OrientationReading:
    """The orientation in an EXIF (TIFF) block, with or without the ``Exif\\0\\0`` prefix."""
    data = block.removeprefix(EXIF_PREFIX)
    if len(data) < _TIFF_HEADER_BYTES:
        return OrientationReading(None, "exif_truncated")
    if data[:2] == b"II":
        order = "<"
    elif data[:2] == b"MM":
        order = ">"
    else:
        return OrientationReading(None, "exif_byte_order_invalid")
    magic, ifd_offset = struct.unpack_from(f"{order}HI", data, 2)
    if magic != 42:
        return OrientationReading(None, "exif_header_invalid")
    if ifd_offset < _TIFF_HEADER_BYTES or ifd_offset + 2 > len(data):
        return OrientationReading(None, "exif_ifd_out_of_bounds")
    (count,) = struct.unpack_from(f"{order}H", data, ifd_offset)
    entries = ifd_offset + 2
    if entries + count * _IFD_ENTRY_BYTES > len(data):
        return OrientationReading(None, "exif_ifd_out_of_bounds")
    for index in range(count):
        entry = entries + index * _IFD_ENTRY_BYTES
        tag, kind, number = struct.unpack_from(f"{order}HHI", data, entry)
        if tag != ORIENTATION_TAG:
            continue
        if kind != _SHORT or number != 1:
            return OrientationReading(None, "orientation_invalid")
        (value,) = struct.unpack_from(f"{order}H", data, entry + 8)
        if not 1 <= value <= 8:
            return OrientationReading(None, "orientation_invalid")
        return OrientationReading(value)
    return OrientationReading(None)


def orientation_block(value: int) -> bytes:
    """A minimal big-endian TIFF structure: one IFD holding only the orientation (26 bytes).
    JPEG wraps it with :data:`EXIF_PREFIX`; PNG ``eXIf`` and WebP ``EXIF`` store it as is."""
    if not 1 <= value <= 8:
        raise ValueError("orientation must be 1-8")
    return (
        b"MM\x00\x2a"
        + struct.pack(">I", _TIFF_HEADER_BYTES)
        + struct.pack(">H", 1)
        + struct.pack(">HHIHH", ORIENTATION_TAG, _SHORT, 1, value, 0)
        + struct.pack(">I", 0)  # no further IFD: no thumbnail
    )


def displayed_size(width: int, height: int, orientation: int | None) -> tuple[int, int]:
    """Width and height as shown: orientations 5-8 rotate by 90 degrees."""
    return (height, width) if orientation in (5, 6, 7, 8) else (width, height)
