"""MP4 and QuickTime uploads: structure checks, metadata read and privacy clean-up, in pure Python
(container inspection only. Inference uses separately submitted browser samples).

Both formats are the ISO base media file format: a sequence of boxes (``size``, ``type``,
payload), nested in container boxes. :func:`inspect_video` walks them strictly and reads:

- the brand (``ftyp``): ``qt  `` is QuickTime, anything else MP4;
- per track (``trak``): the handler (``vide``/``soun``), ``tkhd`` width, height and matrix
  (rotation), ``mdhd`` time scale and duration, the first sample entry's format (codec), and the
  sample count from ``stts``;
- that a ``moov`` box and at least one ``mdat`` box exist.

**Privacy** (as for images, ADR-0012 point 6): boxes that carry user metadata — ``udta``
(QuickTime and iTunes user data, including the ``©xyz`` location), ``meta`` and ``uuid`` (XMP)
— are **neutralised in place**: their type becomes ``free`` and their payload is zeroed. Sizes
and offsets are unchanged, so the media data and its sample tables stay valid without
rewriting the file. Top-level ``meta``/``uuid``/``udta`` boxes are neutralised the same way.

Every failure raises :class:`VideoInvalidError` with a short reason code for logs.
"""

import struct
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import BinaryIO, Final

MAX_BOXES: Final = 100_000
MAX_DEPTH: Final = 12
MAX_SMALL_BOX: Final = 16 * 1024 * 1024  # boxes we read whole (headers, sample tables)
ZERO_CHUNK: Final = 1 << 16

# Container boxes we descend into (the rest are skipped or read whole).
_CONTAINERS: Final = frozenset({b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"dinf"})
_PRIVATE: Final = frozenset({b"udta", b"meta", b"uuid"})
# Recognised sample entries. Codec playback depends on the client.
CODECS: Final[dict[bytes, str]] = {
    b"avc1": "h264",
    b"avc3": "h264",
    b"hvc1": "hevc",
    b"hev1": "hevc",
    b"vp09": "vp9",
    b"av01": "av1",
    b"mp4v": "mpeg4",
    b"jpeg": "mjpeg",
    b"mjpa": "mjpeg",
}
MP4: Final = "video/mp4"
QUICKTIME: Final = "video/quicktime"


class VideoInvalidError(Exception):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class VideoUnsupportedError(VideoInvalidError):
    """Well-formed, but using a codec or feature the worker cannot analyse."""


@dataclass(slots=True)
class _Track:
    handler: bytes = b""
    width: float = 0.0
    height: float = 0.0
    rotation: int = 0
    timescale: int = 0
    duration: int = 0
    codec: bytes = b""
    samples: int = 0


@dataclass(frozen=True, slots=True)
class VideoInfo:
    content_type: str
    width: int  # as displayed (rotation applied)
    height: int
    duration_ms: int
    frame_rate: float
    frame_count: int
    codec: str
    has_audio: bool
    neutralised_boxes: int


@dataclass(slots=True)
class _Walk:
    handle: BinaryIO
    size: int
    boxes: int = 0
    brand: bytes | None = None
    moov: bool = False
    mdat: bool = False
    tracks: list[_Track] = field(default_factory=list)
    private: list[tuple[int, int]] = field(default_factory=list)  # (offset, size)


def _boxes(walk: _Walk, start: int, end: int) -> Iterator[tuple[bytes, int, int, int]]:
    """``(type, box offset, payload offset, box end)`` for the boxes in ``[start, end)``."""
    position = start
    handle = walk.handle
    while position < end:
        if end - position < 8:
            raise VideoInvalidError("truncated_box")
        handle.seek(position)
        header = handle.read(8)
        if len(header) < 8:
            raise VideoInvalidError("truncated_box")
        size, kind = struct.unpack(">I4s", header)
        payload = position + 8
        if size == 1:
            large = handle.read(8)
            if len(large) < 8:
                raise VideoInvalidError("truncated_box")
            (size,) = struct.unpack(">Q", large)
            payload = position + 16
        elif size == 0:
            size = end - position  # extends to the end of its parent (top level: the file)
        if size < payload - position or position + size > end:
            raise VideoInvalidError("box_size_invalid")
        walk.boxes += 1
        if walk.boxes > MAX_BOXES:
            raise VideoInvalidError("too_many_boxes")
        yield kind, position, payload, position + size
        position += size


def _read(walk: _Walk, offset: int, length: int) -> bytes:
    if length > MAX_SMALL_BOX:
        raise VideoInvalidError("box_too_large")
    walk.handle.seek(offset)
    data = walk.handle.read(length)
    if len(data) != length:
        raise VideoInvalidError("truncated_box")
    return data


def _fixed_16_16(value: int) -> float:
    return value / 65536.0


def _rotation(matrix: tuple[int, ...]) -> int:
    """Quarter-turn rotation of a ``tkhd`` matrix (a, b, u, c, d, v, x, y, w)."""
    a, b, _, c, d, *_ = matrix
    one = 0x10000
    if (a, b, c, d) == (0, one, -one, 0):
        return 90
    if (a, b, c, d) == (-one, 0, 0, -one):
        return 180
    if (a, b, c, d) == (0, -one, one, 0):
        return 270
    return 0


def _tkhd(track: _Track, data: bytes) -> None:
    if len(data) < 4:
        raise VideoInvalidError("tkhd_invalid")
    version = data[0]
    # version 0: 4+4+4+4+4 (times, id, reserved, duration) ; version 1: 8+8+4+4+8
    skip = 4 + (32 if version == 1 else 20) + 8 + 2 + 2 + 2 + 2
    if len(data) < skip + 36 + 8:
        raise VideoInvalidError("tkhd_invalid")
    matrix = struct.unpack(">9i", data[skip : skip + 36])
    width, height = struct.unpack(">II", data[skip + 36 : skip + 44])
    track.rotation = _rotation(matrix)
    track.width, track.height = _fixed_16_16(width), _fixed_16_16(height)


def _mdhd(track: _Track, data: bytes) -> None:
    if len(data) < 4:
        raise VideoInvalidError("mdhd_invalid")
    if data[0] == 1:
        if len(data) < 4 + 8 + 8 + 4 + 8:
            raise VideoInvalidError("mdhd_invalid")
        track.timescale, track.duration = struct.unpack(">IQ", data[20:32])
    else:
        if len(data) < 4 + 4 + 4 + 4 + 4:
            raise VideoInvalidError("mdhd_invalid")
        track.timescale, track.duration = struct.unpack(">II", data[12:20])


def _hdlr(track: _Track, data: bytes) -> None:
    if len(data) < 12:
        raise VideoInvalidError("hdlr_invalid")
    track.handler = data[8:12]


def _stsd(track: _Track, data: bytes) -> None:
    if len(data) < 16:
        raise VideoInvalidError("stsd_invalid")
    (count,) = struct.unpack(">I", data[4:8])
    if count < 1:
        raise VideoInvalidError("stsd_empty")
    track.codec = data[12:16]


def _stts(track: _Track, data: bytes) -> None:
    if len(data) < 8:
        raise VideoInvalidError("stts_invalid")
    (count,) = struct.unpack(">I", data[4:8])
    if len(data) < 8 + count * 8:
        raise VideoInvalidError("stts_invalid")
    total = 0
    for index in range(count):
        samples, _delta = struct.unpack(">II", data[8 + index * 8 : 16 + index * 8])
        total += samples
    track.samples = total


_LEAF_READERS: Final = {
    b"tkhd": _tkhd,
    b"mdhd": _mdhd,
    b"hdlr": _hdlr,
    b"stsd": _stsd,
    b"stts": _stts,
}


def _descend(
    walk: _Walk, start: int, end: int, depth: int, track: _Track | None, parent: bytes
) -> None:
    if depth > MAX_DEPTH:
        raise VideoInvalidError("nesting_too_deep")
    for kind, offset, payload, box_end in _boxes(walk, start, end):
        if kind in _PRIVATE:
            walk.private.append((offset, box_end - offset))
            continue
        if kind == b"trak":
            current = _Track()
            walk.tracks.append(current)
            _descend(walk, payload, box_end, depth + 1, current, kind)
        elif kind in _CONTAINERS:
            _descend(walk, payload, box_end, depth + 1, track, kind)
        elif track is not None and kind in _LEAF_READERS:
            # QuickTime also has a data-handler ``hdlr`` in ``minf``: only the media one counts.
            if kind == b"hdlr" and parent != b"mdia":
                continue
            _LEAF_READERS[kind](track, _read(walk, payload, box_end - payload))


def _top_level(walk: _Walk) -> None:
    first = True
    for kind, offset, payload, box_end in _boxes(walk, 0, walk.size):
        if first:
            if kind not in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"):
                raise VideoInvalidError("not_iso_bmff")
            first = False
        if kind == b"ftyp":
            data = _read(walk, payload, min(box_end - payload, 256))
            if len(data) < 8:
                raise VideoInvalidError("ftyp_invalid")
            walk.brand = data[:4]
        elif kind == b"moov":
            if walk.moov:
                raise VideoInvalidError("several_moov")
            walk.moov = True
            _descend(walk, payload, box_end, 1, None, kind)
        elif kind == b"mdat":
            walk.mdat = True
        elif kind in _PRIVATE:
            walk.private.append((offset, box_end - offset))
        elif kind == b"moof":
            raise VideoUnsupportedError("fragmented")


def _neutralise(handle: BinaryIO, boxes: list[tuple[int, int]]) -> None:
    """Rewrite each box as a ``free`` box of the same size with a zeroed payload."""
    for offset, size in boxes:
        handle.seek(offset)
        header = handle.read(8)
        (small,) = struct.unpack(">I", header[:4])
        header_size = 16 if small == 1 else 8
        handle.seek(offset + 4)
        handle.write(b"free")
        handle.seek(offset + header_size)
        remaining = size - header_size
        while remaining > 0:
            step = min(ZERO_CHUNK, remaining)
            handle.write(bytes(step))
            remaining -= step
    handle.flush()


def inspect_video(
    handle: BinaryIO, size: int, *, max_pixels: int, max_duration_s: int
) -> VideoInfo:
    """Checks and cleans the file open in ``handle`` (read-write, binary) in place."""
    if size < 16:
        raise VideoInvalidError("too_small")
    walk = _Walk(handle=handle, size=size)
    _top_level(walk)
    if not walk.moov:
        raise VideoInvalidError("no_moov")
    if not walk.mdat:
        raise VideoInvalidError("no_mdat")
    video = next((t for t in walk.tracks if t.handler == b"vide"), None)
    if video is None:
        raise VideoInvalidError("no_video_track")
    codec = CODECS.get(video.codec)
    if codec is None:
        raise VideoUnsupportedError("codec_not_supported")
    if video.timescale <= 0 or video.duration <= 0 or video.samples <= 0:
        raise VideoInvalidError("timing_invalid")
    width, height = round(video.width), round(video.height)
    if width <= 0 or height <= 0:
        raise VideoInvalidError("dimensions_invalid")
    if video.rotation in (90, 270):
        width, height = height, width
    if width * height > max_pixels:
        raise VideoUnsupportedError("too_many_pixels")
    duration_s = video.duration / video.timescale
    if duration_s > max_duration_s:
        raise VideoUnsupportedError("too_long")
    duration_ms = max(1, round(duration_s * 1000))
    frame_rate = video.samples / duration_s
    if not 0 < frame_rate <= 1000:
        raise VideoInvalidError("frame_rate_invalid")
    _neutralise(handle, walk.private)
    return VideoInfo(
        content_type=QUICKTIME if walk.brand == b"qt  " else MP4,
        width=width,
        height=height,
        duration_ms=duration_ms,
        frame_rate=round(frame_rate, 3),
        frame_count=video.samples,
        codec=codec,
        has_audio=any(t.handler == b"soun" for t in walk.tracks),
        neutralised_boxes=len(walk.private),
    )


def looks_like_video(head: bytes) -> bool:
    """Whether the first bytes are an ISO-BMFF box header of a plausible first box."""
    return len(head) >= 8 and head[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip")
