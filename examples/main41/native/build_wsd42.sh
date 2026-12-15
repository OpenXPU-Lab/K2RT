#!/usr/bin/env sh
# SPDX-License-Identifier: Apache-2.0
set -eu

if [ "$#" -ne 2 ]; then
    echo 'usage: sh build_wsd42.sh DIRECTORY_WITH_17_LAYER_PLAN_INC PRIVATE_PROVIDER_ROOT' >&2
    exit 2
fi
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo=$(realpath "$here/../../..")
plan=$(realpath "$1")
private=$(realpath "$2")
lib="$private/lib"
provider=libk2rt-v04-native17.so
plugin=libk2rt42-wsd.so
test -f "$plan/plan.inc"
test -f "$lib/$provider"
test ! -e "$lib/$plugin"
test ! -L "$lib/$plugin"
tmp=$(mktemp -d "$lib/.main42-wsd-build.XXXXXX")
trap 'rm -f "$tmp/$plugin"; rmdir "$tmp"' EXIT HUP INT TERM
unset LD_PRELOAD LD_LIBRARY_PATH
"${CXX:-c++}" -O3 -std=c++17 -Wall -Wextra -Werror -fPIC -shared -pthread \
    -include "$here/src/dispatch42_wsd.h" -I"$plan" -I"$private/source/backends/kl1/v04" -I"$private/source/include" \
    -I"$repo/include" -I"$here/../llama" -I"$here/src" \
    "$here/src/resident42_wsd.cpp" "$here/src/dispatch42_wsd.cpp" "$here/src/pack.cpp" \
    "$here/src/adapter.cpp" "$here/src/iq2s.cpp" "$here/src/halfbound.cpp" \
    "$here/src/iq3xxs.cpp" "$here/src/id18r.cpp" \
    -L"$lib" -l:"$provider" -ldl -Wl,-z,defs -Wl,-z,now '-Wl,-rpath,$ORIGIN' \
    -o "$tmp/$plugin"
readelf -d "$tmp/$plugin" | grep -F "Shared library: [$provider]"
readelf -V "$tmp/$plugin" | grep -Fq 'K2RT_Q414_1.0'
ln "$tmp/$plugin" "$lib/$plugin"
sha256sum "$lib/$plugin"
