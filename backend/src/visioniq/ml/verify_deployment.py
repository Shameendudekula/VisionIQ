"""Offline preflight for the complete, read-only production model share."""

import hashlib
import sys
from pathlib import Path

from visioniq.ml.catalogue import FILES, SHA256, checkpoint
from visioniq.ml.generated_items import MAX_SIZE, bank_path, read_bank


def verify_file(path: Path, expected: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or unsafe artifact: {path.name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {path.name}")


def verify(bank_sha256: str) -> None:
    for key, name in FILES.items():
        verify_file(checkpoint(key), SHA256[name])
    bank = bank_path()
    if bank.lstat().st_size > MAX_SIZE:
        raise ValueError("Oversized reference bank")
    verify_file(bank, bank_sha256)
    # Verify the detector binding, label order, row format and numerical fit.
    read_bank(bank)


if __name__ == "__main__":
    verify(sys.argv[1])
    print("Both checkpoints and generated references verified")
