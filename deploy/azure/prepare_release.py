"""Generate a private, paused ARM parameter file without contacting Azure."""

import argparse
import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

# Known pre-hardening backend/ML pairs in the old parameter file and live revisions.
LEGACY = ("2451b31afc96", "148b0ecd5aa8", "730c698c5fc7", "86f08b8df0cc")
REQUIRED = {
    "webOrigin",
    "redisHost",
    "smtpUsername",
    "emailFrom",
    "databaseUrl",
    "databaseDirectUrl",
    "redisUrl",
    "redisPassword",
    "secretKey",
    "edgeSecret",
    "smtpPassword",
    "inviteSecret",
}


def prepare(source: Path, target: Path, backend: str, ml: str) -> None:
    for digest in (backend, ml):
        if not re.fullmatch("[0-9a-f]{64}", digest) or digest.startswith(LEGACY):
            raise ValueError(
                "Expected reviewed SHA-256 digests from a hardened release"
            )
    if backend == ml:
        raise ValueError("API and ML must be separate images")
    if source.is_symlink() or not source.is_file() or source.stat().st_mode & 0o077:
        raise ValueError("Use a private source file (0600)")
    document = json.loads(source.read_text())
    params = document["parameters"]
    if not REQUIRED.issubset(params) or params.keys() - REQUIRED - {
        "backendImage",
        "mlImage",
        "backendDigest",
        "mlDigest",
        "inferencePaused",
        "downloadCheckpoints",
        "registrationInviteOnly",
    }:
        raise ValueError("Review missing or unexpected overrides before release")
    redis = urlsplit(params["redisUrl"]["value"])
    if (
        redis.scheme != "rediss"
        or redis.hostname != params["redisHost"]["value"]
        or redis.port != 6379
        or redis.path != "/0"
        or redis.query
        or redis.fragment
    ):
        raise ValueError("Require one verified TLS Redis origin shared with the scaler")
    for old in ("backendImage", "mlImage"):
        params.pop(old, None)
    for name, value in {
        "backendDigest": backend,
        "mlDigest": ml,
        "inferencePaused": True,
        "downloadCheckpoints": False,
        "registrationInviteOnly": True,
    }.items():
        params[name] = {"value": value}
    if (
        target.parent.resolve() != source.parent.resolve()
        or target.parent.stat().st_mode & 0o077
    ):
        raise ValueError("Keep both files in the same private directory (0700)")
    with os.fdopen(
        os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w"
    ) as out:
        json.dump(document, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("backend_digest")
    parser.add_argument("ml_digest")
    args = parser.parse_args()
    try:
        prepare(args.source, args.target, args.backend_digest, args.ml_digest)
    except (KeyError, TypeError, ValueError, OSError):
        parser.error(
            "No usable release file. Check digests, permissions, Redis, parameters and output name."
        )
