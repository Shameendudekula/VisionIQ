"""Offline copy of one read-only VisionIQ data volume to a new empty volume."""

import hashlib
import os
import shutil
import stat
from pathlib import Path

UID = 10001


def digest(path: Path) -> bytes:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def copy_tree(source: Path, target: Path) -> int:
    if (
        source.is_symlink()
        or target.is_symlink()
        or not source.is_dir()
        or not target.is_dir()
    ):
        raise ValueError("Both endpoints must be directories")
    if target.resolve().is_relative_to(source.resolve()) or any(target.iterdir()):
        raise ValueError("Destination must be separate and empty")
    count = 0
    for entry in source.iterdir():
        dest = target / entry.name
        mode = entry.lstat().st_mode
        if stat.S_ISDIR(mode):
            dest.mkdir(mode=0o700)
            count += copy_tree(entry, dest)
        elif stat.S_ISREG(mode):
            with entry.open("rb") as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            if digest(entry) != digest(dest):
                raise ValueError("Content verification failed")
            shutil.copystat(entry, dest)
            dest.chmod(0o600)
            os.chown(dest, UID, UID)
            count += 1
        else:
            raise ValueError("Refusing links or special files")
    shutil.copystat(source, target)
    target.chmod(0o700)
    os.chown(target, UID, UID)
    return count


if __name__ == "__main__":
    os.umask(0o077)
    if not os.statvfs("/original").f_flag & os.ST_RDONLY:
        raise SystemExit("Source must be mounted read-only")
    print("Verified files:", copy_tree(Path("/original"), Path("/copy")))
