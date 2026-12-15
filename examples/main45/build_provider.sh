#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# = 4 ]] || { echo 'usage: build_provider.sh PROVIDER17_ROOT MAIN43_FULL_ASSETS Q6_OUT FOLD_OUT' >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "$here/../..")
provider=$(realpath "$1")
assets=$(realpath "$2")
lib="$provider/lib"
source="$provider/source"
soname=libk2rt-v04-native17.so
plugin=libk2rt45-full.so
test -f "$lib/$soname"
test ! -e "$lib/$plugin"
test ! -L "$lib/$plugin"
test ! -e "$provider/assets45"
test ! -L "$provider/assets45"
tmp=$(mktemp -d "$provider/.main45-build.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
sh "$here/stage44.sh" "$repo" "$tmp/stage" "$3/a/kunlun-q6-quant.bin" "$3/a/kunlun-q6-onchip.bin" "$4/a/iq3_corr.bin"
python3 -IB "$here/verify.py" assets "$assets" "$tmp/stage/assets"
cd "$tmp/stage"
unset LD_PRELOAD LD_LIBRARY_PATH
"${CXX:-c++}" -DK2RT_MOE44_GU=1 -O3 -march=haswell -std=c++17 -Wall -Wextra -Werror -fPIC -shared -pthread \
    -I"$source/backends/kl1/v04" -I"$source/include" -I"$repo/include" \
    resident.cpp dispatch.cpp pack.cpp adapter.cpp iq2s.cpp halfbound.cpp iq3xxs.cpp id18r.cpp wsd43.cpp \
    -L"$lib" -l:"$soname" -ldl -Wl,-z,defs -Wl,-z,now '-Wl,-rpath,$ORIGIN' -o "$tmp/$plugin"
readelf -d "$tmp/$plugin" | grep -F "Shared library: [$soname]"
readelf -V "$tmp/$plugin" | grep -F K2RT_Q414_1.0 >/dev/null
nm -D --defined-only "$tmp/$plugin" | grep -E ' T k2rt44_head_v1$'
mv -T --no-clobber assets "$provider/assets45"
test ! -e assets
ln "$tmp/$plugin" "$lib/$plugin"
sha256sum "$lib/$plugin"
