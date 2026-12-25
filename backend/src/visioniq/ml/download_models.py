"""Explicit, atomic download. Do not silently overwrite a corrupt cache entry."""

import tempfile
from pathlib import Path

import torch

from visioniq.ml.catalogue import FILES, SHA256, available, checkpoint

if __name__ == "__main__":
    for key, name in FILES.items():
        dest = checkpoint(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if not available(key):
                raise RuntimeError(f"Checksum mismatch for {name}")
            continue
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            part = Path(tmp) / name
            torch.hub.download_url_to_file(
                "https://download.pytorch.org/models/" + name,
                str(part),
                hash_prefix=SHA256[name],
            )
            part.replace(dest)
        print(f"Verified {name}")
