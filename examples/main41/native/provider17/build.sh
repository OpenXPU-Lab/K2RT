#!/usr/bin/env sh
set -eu

if [ "$#" -ne 5 ]; then
    echo 'usage: sh provider17/build.sh PUBLIC_K2RT_TREE XRE_INCLUDE XRE_ELF RUST_LIBK2RT_SO NEW_PRIVATE_ROOT' >&2
    exit 2
fi

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
public=$(realpath "$1")
headers=$(realpath "$2")
xre=$(realpath "$3")
owner=$(realpath "$4")
mkdir "$5"
root=$(realpath "$5")
export LC_ALL=C K2RT_ENABLE_SDNN_BIND=1 K2RT_ENABLE_PAIR_STUDY=0 K2RT_ENABLE_TIER9=0
unset LD_PRELOAD LD_LIBRARY_PATH
python3 -IB "$here/stage.py" "$public" "$root/source"
sh "$root/source/backends/kl1/v04/build.sh" "$headers" "$xre" "$owner" "$root/lib"
mv "$root/lib/libk2rt-v04-native.so" "$root/lib/libk2rt-v04-native17.so"
nm -D --defined-only "$root/lib/libk2rt-v04-native17.so" > "$root/exports.log"
grep -F 'k2rt_v04_launch@@K2RT_Q414_1.0' "$root/exports.log"
grep -F 'k2rt_v04_probe_aperture@@K2RT_Q414_1.0' "$root/exports.log"
grep -F 'k2rt_v04_bind_sd@@K2RT_Q414_1.0' "$root/exports.log"
if grep -Eq 'k2rt_v04_workspace_(alloc|budget)@|@@K2RT_V04_' "$root/exports.log"; then exit 1; fi
if readelf -d "$root/lib/libk2rt-v04-native17.so" | grep -F '(SONAME)'; then
    echo 'unexpected private provider SONAME' >&2
    exit 1
fi
sha256sum "$root/lib/libk2rt-v04-native17.so"
