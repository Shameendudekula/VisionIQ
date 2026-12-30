#!/bin/sh
# Run only after a verified backup and stopping writers. No cutover or deletion.
set -eu
image=${1:?Supply a locally built hardened API image}
project=visioniq_release
docker image inspect "$image" >/dev/null
for kind in media models; do
  src="${project}_${kind}"
  test "$(docker volume inspect -f '{{index .Labels "com.docker.compose.project"}}' "$src")" = "$project"
  test -z "$(docker ps -q --filter volume="$src")" || {
    echo "Stop all writers before copying $kind" >&2
    exit 1
  }
  if docker volume inspect "${src}_uid10001" >/dev/null 2>&1; then
    echo "Target exists. Refusing to reuse it." >&2
    exit 1
  fi
done
for kind in media models; do
  src="${project}_${kind}"
  dst="${src}_uid10001"
  docker volume create "$dst" >/dev/null
  docker run --pull=never --rm -i --network none --read-only --user 0:0 \
    --cap-drop ALL --cap-add CHOWN --cap-add DAC_OVERRIDE --security-opt no-new-privileges \
    --mount "type=volume,source=$src,target=/original,readonly,volume-nocopy" \
    --mount "type=volume,source=$dst,target=/copy,volume-nocopy" \
    "$image" python - < scripts/copy_private_volume.py
  docker run --pull=never --rm --network none --read-only --cap-drop ALL \
    --mount "type=volume,source=$dst,target=/copy,volume-nocopy" \
    "$image" python -c 'import os,pathlib
assert os.getuid()==10001 and os.access("/copy", os.W_OK)
for p in pathlib.Path("/copy").rglob("*"):
    assert p.stat().st_uid==10001 and os.access(p,os.R_OK | os.W_OK)'
done
echo "Both copies verified. No running stack has been changed."
