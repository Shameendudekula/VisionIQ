"""Install generated training rows into the shared cache without replacing existing data."""

import hashlib
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from visioniq.ml.generated_items import MAX_SIZE, bank_path, read_bank


def main(expected: str) -> None:
    data = sys.stdin.buffer.read(MAX_SIZE + 1)
    if len(data) > MAX_SIZE or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Reference data checksum mismatch")
    dest = bank_path()
    with NamedTemporaryFile(dir=dest.parent) as staged:
        staged.write(data)
        staged.flush()
        path = Path(staged.name)
        read_bank(path)
        # API and frame worker may use different non-root users.
        path.chmod(0o644)
        try:
            os.link(path, dest)
        except FileExistsError:
            if (
                dest.is_symlink()
                or not dest.is_file()
                or dest.stat().st_size != len(data)
                or dest.read_bytes() != data
            ):
                raise ValueError(
                    "Refusing to overwrite existing reference data"
                ) from None
    print("Verified generated region data", expected)


if __name__ == "__main__":
    main(sys.argv[1])
