import hashlib
from pathlib import Path

import pytest

from visioniq.ml.verify_deployment import verify, verify_file


def test_artifact_integrity(tmp_path: Path) -> None:
    artifact = tmp_path / "weights"
    digest = hashlib.sha256(b"approved").hexdigest()
    with pytest.raises(ValueError, match="Missing"):
        verify_file(artifact, digest)
    artifact.write_bytes(b"approved")
    verify_file(artifact, digest)
    link = tmp_path / "link"
    link.symlink_to(artifact)
    with pytest.raises(ValueError, match="unsafe"):
        verify_file(link, digest)
    artifact.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checksum"):
        verify_file(artifact, digest)


def test_empty_share_stays_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VISIONIQ_MODEL_CACHE", str(tmp_path))
    with pytest.raises(ValueError, match="Missing"):
        verify("0" * 64)
    assert not list(tmp_path.iterdir())
