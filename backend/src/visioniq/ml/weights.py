"""Model weights: downloaded only from the registry's HTTPS URL and verified against its SHA-256
**before** they are moved into the cache or loaded (docs/model-registry.md, "Weights policy").

The cache directory holds owner-only files (``0600``). A file whose checksum does not match is
never loaded; a failed or mismatching download leaves nothing behind.
"""

import hashlib
import os
import ssl
import urllib.request
from pathlib import Path

from visioniq.ml.errors import WeightsChecksumError, WeightsMissingError
from visioniq.ml.types import ModelSpec, WeightsSource

_CHUNK = 1 << 20


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source(spec: ModelSpec) -> WeightsSource:
    if spec.weights is None:
        raise WeightsMissingError(spec.key, "no_weights_source")
    return spec.weights


def weights_path(spec: ModelSpec, cache_dir: Path) -> Path:
    return cache_dir / _source(spec).filename


def verified_weights(spec: ModelSpec, cache_dir: Path) -> Path:
    """The cached weights file, after checking its size and SHA-256."""
    path = weights_path(spec, cache_dir)
    if not path.is_file():
        raise WeightsMissingError(spec.key)
    source = _source(spec)
    if path.stat().st_size != source.size_bytes or file_sha256(path) != source.sha256:
        raise WeightsChecksumError(spec.key)
    return path


def fetch_weights(spec: ModelSpec, cache_dir: Path, *, timeout_s: float = 120.0) -> Path:
    """Download the weights if they are not cached yet; verify either way."""
    path = weights_path(spec, cache_dir)
    if path.exists():
        return verified_weights(spec, cache_dir)
    cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.part")
    digest = hashlib.sha256()
    # The registry refuses anything but https:// URLs (WeightsSource).
    request = urllib.request.Request(  # noqa: S310
        _source(spec).url, headers={"User-Agent": "visioniq-models/1"}
    )
    try:
        fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with (
            os.fdopen(fd, "wb") as target,
            urllib.request.urlopen(  # noqa: S310 - the registry only allows https URLs
                request, context=ssl.create_default_context(), timeout=timeout_s
            ) as response,
        ):
            for chunk in iter(lambda: response.read(_CHUNK), b""):
                digest.update(chunk)
                target.write(chunk)
        if (
            partial.stat().st_size != _source(spec).size_bytes
            or digest.hexdigest() != _source(spec).sha256
        ):
            raise WeightsChecksumError(spec.key, "download")
        partial.rename(path)
    finally:
        partial.unlink(missing_ok=True)
    return path
