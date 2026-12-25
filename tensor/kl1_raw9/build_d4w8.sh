#!/usr/bin/env bash
set -euo pipefail
cd /src
source /src/tools/kl1/build_kernel.sh
build=$(mktemp -d)
trap 'rm -r -- "$build"' EXIT
cp /pkg/sdk.tgz "$build/sdk.tgz"
src=/src/tensor/kl1_raw9
for arm in a b; do
    (
        mkdir "/out/$arm"
        init_kl1 "$build/sdk.tgz"
        trap 'rm -r -- "$build_root"' EXIT
        header="$xtdk/lib/clang/10.0.1/include/xpu/kernel/sdcdnn_header.h"
        sha256sum "$header" | tee "/out/$arm/header.sha256"
        grep -n -E 'MAC_INT8_D4W8|define mm_(acc_)?int4' "$header" | tee "/out/$arm/header-selector.txt"
        build_kl1 k2rt_raw9_d4w8 "$src/d4w8.xpu" "/out/$arm/raw"
    ) 2>&1 | tee "/out/build-$arm.log"
done
for extension in bin elf ll; do cmp "/out/a/raw.$extension" "/out/b/raw.$extension"; done
cmp /out/a/raw.asm <(sed 's@^/out/b/raw.elf:@/out/a/raw.elf:@' /out/b/raw.asm)
sdk="${K2RT_SDK_ARCHIVE_PREFIX:?set K2RT_SDK_ARCHIVE_PREFIX}"/xre
tar -xzf "$build/sdk.tgz" -C "$build" "$sdk/include" "$sdk/so"
xre="$build/$sdk"
echo "9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0  $xre/so/libxpurt.so" | sha256sum -c -
if [[ ! -e "$xre/so/libxpurt.so.1" ]]; then ln -s libxpurt.so "$xre/so/libxpurt.so.1"; fi
for arm in a b; do
    mkdir "$build/$arm"
    /usr/bin/python3 -B "$src/d4w8_host.py" "$src" "$build/$arm/d4w8.cpp"
    /usr/bin/c++ -std=c++17 -O2 -Wall -Wextra -Werror -isystem "$xre/include" \
      "$build/$arm/d4w8.cpp" "$xre/so/libxpurt.so" -Wl,-rpath,"$xre/so" -o "$build/$arm/raw9-d4w8-host" \
      > "/out/host-build-$arm.log" 2>&1
done
cmp "$build/a/d4w8.cpp" "$build/b/d4w8.cpp"
cmp "$build/a/raw9-d4w8-host" "$build/b/raw9-d4w8-host"
ldd -r "$build/a/raw9-d4w8-host" > /out/host-linkage.txt
if grep -E 'not found|undefined symbol' /out/host-linkage.txt; then exit 1; fi
status=0
"$build/a/raw9-d4w8-host" 0 missing.img missing.a missing.w missing.y 1 16 32 2 4 16 0 1 > /out/host-negative.log 2>&1 || status=$?
test "$status" = 1
grep -F 'invalid raw9 geometry' /out/host-negative.log
/usr/bin/python3 - "$src" "$build" <<'PY' > /out/host-identities.json
from hashlib import sha256
import json
from pathlib import Path
import sys
source, build = map(Path, sys.argv[1:])
sources = {name: source / name for name in ("host.cpp", "d4w8_host.py", "d4w8.xpu", "build_d4w8.sh")}
files = dict(sources, generated=build / "a/d4w8.cpp", host_a=build / "a/raw9-d4w8-host", host_b=build / "b/raw9-d4w8-host")
print(json.dumps({name: sha256(path.read_bytes()).hexdigest() for name, path in files.items()}, indent=2))
PY
