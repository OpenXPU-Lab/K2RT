#!/usr/bin/env sh
# SPDX-License-Identifier: Apache-2.0
set -eu
if [ "$#" -ne 3 ]; then
    echo 'usage: sh build.sh slim|full PLAN_ROOT STAGED_PROVIDER_ROOT' >&2
    exit 2
fi
profile=$1
case "$profile" in slim|full) ;; *) exit 2 ;; esac
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
plan=$(realpath "$2/$profile")
provider=$(realpath "$3")
lib="$provider/lib"
soname=libk2rt-v04-native17.so
plugin=libk2rt43-$profile.so
test -f "$plan/plan.inc"
test -f "$lib/$soname"
test ! -e "$lib/$plugin"
test ! -L "$lib/$plugin"
tmp=$(mktemp -d "$lib/.main43-build.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
sh "$here/stage_sources.sh" "$tmp"
unset LD_PRELOAD LD_LIBRARY_PATH
"${CXX:-c++}" -O3 -march=haswell -std=c++17 -Wall -Wextra -Werror -fPIC -shared -pthread \
    -I"$plan" -I"$provider/source/backends/kl1/v04" -I"$provider/source/include" -I"$here/../../../include" \
    "$tmp/resident.cpp" "$tmp/dispatch.cpp" "$tmp/pack.cpp" "$tmp/adapter.cpp" \
    "$tmp/iq2s.cpp" "$tmp/halfbound.cpp" "$tmp/iq3xxs.cpp" "$tmp/id18r.cpp" "$tmp/wsd43.cpp" \
    -L"$lib" -l:"$soname" -ldl -Wl,-z,defs -Wl,-z,now '-Wl,-rpath,$ORIGIN' -o "$tmp/$plugin"
readelf -d "$tmp/$plugin" | grep -F "Shared library: [$soname]"
readelf -V "$tmp/$plugin" | grep -Fq 'K2RT_Q414_1.0'
ln "$tmp/$plugin" "$lib/$plugin"
sha256sum "$lib/$plugin"
