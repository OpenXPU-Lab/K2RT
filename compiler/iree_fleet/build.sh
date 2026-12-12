#!/bin/bash
# Usage: bash compiler/iree_fleet/build.sh FROZEN VENDOR RUNTIME NEW_OUTPUT [CACHED_RUNTIME]
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1
here=$(cd "$(dirname "$0")" && pwd)
vendor=$(realpath "$2")
runtime=$(realpath "$3")
mkdir "$4"
out=$(realpath "$4")
if [ "$#" = 5 ]; then
  work=$(realpath "$5")
else
  tmp=$(mktemp -d)
  trap 'rm -rf -- "$tmp"' EXIT
  work=$tmp/iree
  bash "$here/runtime.sh" "$1" "$work"
fi
cd "$here/../.."
iree-compile --version | tee "$out/compiler.txt"
grep -q '2b05c5dbb2f2ecb27c0d3941e80ee8d2f16e890d' "$out/compiler.txt"
python3 "$here/graph.py" "$runtime/ptq.bin" "$out"
cp "$out/graph.inc" "$work/"
ninja -C "$work/build" -j 8 fleet_hal
python3 "$here/adapt.py" "$out"
bash "$out/adapted.sh" "$vendor" "$runtime" "$out" "$PWD" "$work"
sha256sum "$out"/gate.{mlir,vmfb} "$out"/plan.json "$out"/release/* > "$out/release.sha256"
