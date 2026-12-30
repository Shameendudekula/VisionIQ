#!/bin/sh
# Offline release check. Only disposable container filesystems are written.
set -eu
: "${1:?API image}" "${2:?ML image}" "${3:?frontend image}"
for image in "$1" "$2"; do
  docker run --pull=never --rm -i --network none "$image" python - <<'PY'
import os
from pathlib import Path
from uuid import uuid4

from visioniq.storage.keys import media_original_key
from visioniq.storage.local import LocalStorage

assert (os.getuid(), os.getgid()) == (10001, 10001)
assert not os.access("/app/src", os.W_OK)
assert os.access("/models", os.W_OK)  # fresh provisioning directory before read-only mounts
store = LocalStorage(Path("/data/media"), min_free_bytes=0)
key = media_original_key(uuid4(), uuid4(), "jpg")
assert store.write(key, [b"test"], max_bytes=4) == 4
with store.open(key) as stream:
    assert stream.read() == b"test"
assert store.delete(key)
PY
done
docker run --pull=never --rm --network none "$3" node -e '
  const fs = require("node:fs");
  if (process.getuid() === 0) throw Error("frontend runs as root");
  fs.accessSync(".next/cache", fs.constants.W_OK);
  fs.accessSync("server.js", fs.constants.R_OK);
'
