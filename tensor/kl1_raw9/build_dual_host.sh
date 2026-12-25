#!/usr/bin/env bash
set -euo pipefail
build=$(mktemp -d)
trap 'rm -r -- "$build"' EXIT
cp /pkg/sdk.tgz "$build/sdk.tgz"
echo "ac883d6be8c1ecccb18a26a5ee2d62fac90b4b9556642ce65c147ca800f1ca7a  $build/sdk.tgz" | sha256sum -c -
sdk="${K2RT_SDK_ARCHIVE_PREFIX:?set K2RT_SDK_ARCHIVE_PREFIX}"/xre
tar -xzf "$build/sdk.tgz" -C "$build" "$sdk/include" "$sdk/so"
xre="$build/$sdk"
echo "9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0  $xre/so/libxpurt.so" | sha256sum -c -
if [[ ! -e "$xre/so/libxpurt.so.1" ]]; then
    ln -s libxpurt.so "$xre/so/libxpurt.so.1"
fi
src=/src/tensor/kl1_raw9
for arm in a b; do
    mkdir "$build/$arm"
    /usr/bin/python3 - "$src" "$build/$arm" <<'PY'
from pathlib import Path
import sys
source, destination = map(Path, sys.argv[1:])
archived = (source / "host.cpp").read_bytes()
marker = b"\nint main("
assert archived.count(marker) == 1
(destination / "raw9_common.inc").write_bytes(archived.split(marker, 1)[0] + b"\n")
PY
    /usr/bin/c++ -std=c++17 -O2 -Wall -Wextra -Werror -isystem "$xre/include" -I"$build/$arm" \
      "$src/host_dual.cpp" "$xre/so/libxpurt.so" -Wl,-rpath,"$xre/so" -o "$build/$arm/raw9-dual-host" \
      > "/out/host-build-$arm.log" 2>&1
done
cmp "$build/a/raw9_common.inc" "$build/b/raw9_common.inc"
cmp "$build/a/raw9-dual-host" "$build/b/raw9-dual-host"
ldd -r "$build/a/raw9-dual-host" > /out/host-linkage.txt
if grep -E 'not found|undefined symbol' /out/host-linkage.txt; then exit 1; fi
status=0
"$build/a/raw9-dual-host" 0 missing.img missing.a missing.w missing.y 4 16 32 2 4 17 0 1 /missing.release \
  > /out/host-negative.log 2>&1 || status=$?
test "$status" = 1
grep -F 'invalid raw9 geometry' /out/host-negative.log
/usr/bin/python3 - "$src" "$build" <<'PY' > /out/host-identities.json
from hashlib import sha256
import json
from pathlib import Path
import sys
source, build = map(Path, sys.argv[1:])
sources = {name: source / name for name in ("host.cpp", "host_dual.cpp", "dual_control.py", "build_dual_host.sh")}
files = dict(sources, common=build / "a/raw9_common.inc", host_a=build / "a/raw9-dual-host", host_b=build / "b/raw9-dual-host")
print(json.dumps({name: sha256(path.read_bytes()).hexdigest() for name, path in files.items()}, indent=2))
PY
