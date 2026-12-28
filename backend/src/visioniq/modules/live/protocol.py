"""Messages of live detection (ADR-0015; docs/api-reference.md#live-detection).

Framework-free (no PyTorch, no Pillow): the API imports it, and so does the live worker.

**Browser → API** (WebSocket ``/api/v1/live/ws``): JSON text messages (``start``, ``config``,
``stop``) and binary frames. A frame is a 4-byte big-endian sequence number followed by one
JPEG, PNG or WebP image.

**API ↔ live worker** (Redis): each message is one Redis string, ``VQL1`` + a 4-byte big-endian
header length + a JSON object (at most 16 KiB) + an optional binary payload (the image). The API
pushes requests onto the chosen worker's own queue (``visioniq:live:queue:{worker}``); the worker
replies on the session's reply list (``visioniq:live:reply:{session}``), which expires on its own.
Requests carry a deadline (epoch seconds): a worker skips a request the API stopped waiting for.

**Camera modes.** A session opened with a ``mode`` (``detect``, ``match`` or ``trained``) runs the
same functions as the per-frame HTTP endpoint (``POST /api/v1/live``), with the same frame limits,
so a deployment can carry every live-camera mode over the socket. Its result rows travel in the
reply's payload as one JSON document (:func:`encode_body`), because an item descriptor (2,048
floats) does not fit in a header; the descriptor is packed as base64 float32, which is lossless.
"""

import base64
import json
import struct
import uuid
from typing import Any, Final

MAGIC: Final = b"VQL1"
MAX_HEADER_BYTES: Final = 16 * 1024
_LENGTH = struct.Struct(">I")

QUEUE_PREFIX: Final = "visioniq:live:queue:"
REPLY_PREFIX: Final = "visioniq:live:reply:"
USERS_PREFIX: Final = "visioniq:live:users:"
REPLY_TTL_MS: Final = 30_000
# A worker forgets a camera session (its tracker) after this long without a request.
IDLE_SESSION_S: Final = 120.0

# Worker request operations.
OPEN: Final = "open"
FRAME: Final = "frame"
CLOSE: Final = "close"
# Worker reply operations.
OPENED: Final = "opened"
RESULT: Final = "result"
ERROR: Final = "error"

# Error codes a worker may reply with.
MODEL_UNAVAILABLE: Final = "model_unavailable"
MODEL_TASK_MISMATCH: Final = "model_task_mismatch"
LOAD_FAILED: Final = "load_failed"
FRAME_INVALID: Final = "frame_invalid"
FRAME_TOO_LARGE: Final = "frame_too_large"
SESSION_UNKNOWN: Final = "session_unknown"
INFERENCE_FAILED: Final = "inference_failed"
CHECKPOINT_UNAVAILABLE: Final = "checkpoint_unavailable"
TRAINED_UNAVAILABLE: Final = "trained_unavailable"

# Camera modes (the HTTP endpoint's `mode`) and their frame limits, identical to that endpoint's.
MODES: Final = ("detect", "match", "trained")
MODE_FRAME_PIXELS: Final = 640 * 480
MODE_FRAME_SIDE: Final = 1280
MODE_JPEG_QUALITY: Final = 88
EMBEDDING_DIMS: Final = 2048

IMAGE_SIGNATURES: Final = (b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")


class ProtocolError(ValueError):
    """A malformed message (never echoes its content)."""


def encode(header: dict[str, Any], payload: bytes = b"") -> bytes:
    text = json.dumps(header, separators=(",", ":"), allow_nan=False).encode()
    if len(text) > MAX_HEADER_BYTES:
        raise ProtocolError("header too large")
    return MAGIC + _LENGTH.pack(len(text)) + text + payload


def decode(data: bytes) -> tuple[dict[str, Any], bytes]:
    if len(data) < len(MAGIC) + _LENGTH.size or not data.startswith(MAGIC):
        raise ProtocolError("not a live message")
    (length,) = _LENGTH.unpack_from(data, len(MAGIC))
    start = len(MAGIC) + _LENGTH.size
    if length > MAX_HEADER_BYTES or start + length > len(data):
        raise ProtocolError("bad header length")
    try:
        header = json.loads(data[start : start + length])
    except (ValueError, UnicodeDecodeError):
        raise ProtocolError("header is not JSON") from None
    if not isinstance(header, dict):
        raise ProtocolError("header is not an object")
    return header, data[start + length :]


def encode_body(body: dict[str, Any]) -> bytes:
    """A camera-mode result as a reply payload; ``embedding`` (floats) is packed as float32."""
    values = dict(body)
    embedding = values.pop("embedding", None)
    if embedding is not None:
        packed = struct.pack(f"<{len(embedding)}f", *embedding)
        values["embedding_f32"] = base64.b64encode(packed).decode("ascii")
    return json.dumps(values, separators=(",", ":"), allow_nan=False).encode()


def decode_body(payload: bytes) -> dict[str, Any]:
    """The inverse of :func:`encode_body`; :class:`ProtocolError` if it is malformed."""
    try:
        body = json.loads(payload)
    except (ValueError, UnicodeDecodeError):
        raise ProtocolError("body is not JSON") from None
    if not isinstance(body, dict):
        raise ProtocolError("body is not an object")
    packed = body.pop("embedding_f32", None)
    if packed is not None:
        try:
            raw = base64.b64decode(packed, validate=True)
        except (ValueError, TypeError):
            raise ProtocolError("bad embedding") from None
        if len(raw) % 4:
            raise ProtocolError("bad embedding")
        body["embedding"] = list(struct.unpack(f"<{len(raw) // 4}f", raw))
    return body


def looks_like_image(data: bytes) -> bool:
    """JPEG, PNG or WebP by signature (the worker decodes and checks it fully)."""
    return data.startswith(IMAGE_SIGNATURES) or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")


def parse_client_frame(data: bytes) -> tuple[int, bytes]:
    """``(sequence number, image bytes)`` of a binary WebSocket frame."""
    if len(data) <= _LENGTH.size:
        raise ProtocolError("frame too short")
    (seq,) = _LENGTH.unpack_from(data, 0)
    return seq, data[_LENGTH.size :]


def client_frame(seq: int, image: bytes) -> bytes:
    """The binary WebSocket frame for ``image`` (tests and tools; browsers build the same)."""
    return _LENGTH.pack(seq & 0xFFFFFFFF) + image


def queue_key(worker_id: str) -> str:
    return QUEUE_PREFIX + worker_id


def reply_key(session_id: uuid.UUID | str) -> str:
    return f"{REPLY_PREFIX}{session_id}"


def users_key(user_id: uuid.UUID | str) -> str:
    return f"{USERS_PREFIX}{user_id}"
