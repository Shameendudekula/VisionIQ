"""Copy the two owner-supplied weights from a read-only mount. No network access."""

import hashlib
import os
import shutil
import tempfile
from pathlib import Path

from visioniq.ml.catalogue import FILES, SHA256, available, checkpoint


def main() -> None:
    for key, name in FILES.items():
        dest = checkpoint(key)
        source = Path("/input") / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                stage = Path(tmp) / name
                with source.open("rb") as src, stage.open("xb") as target:
                    shutil.copyfileobj(src, target)
                with stage.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != SHA256[name]:
                        raise ValueError(f"{name} checksum mismatch")
                os.link(stage, dest)
        if not available(key):
            raise ValueError(f"{name} existing file failed verification")
        print(key, "verified")


if __name__ == "__main__":
    main()
