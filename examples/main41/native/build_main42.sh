#!/usr/bin/env sh
set -eu

if [ "$#" -ne 2 ]; then
    echo 'usage: sh build_main42.sh DIRECTORY_CONTAINING_PLAN_INC PRIVATE_PROVIDER_ROOT' >&2
    exit 2
fi

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo=$(realpath "$here/../../..")
plan=$(realpath "$1")
private=$(realpath "$2")
lib="$private/lib"
provider=libk2rt-v04-native17.so
mode_arg=
case "${K2RT42_Q8_RECOVERY:-0}" in
    0) plugin=libk2rt42.so; dispatcher=dispatch.cpp ;;
    1) plugin=libk2rt42-recovery.so; dispatcher=dispatch42_recovery.cpp; mode_arg=-DK2RT42_Q8_RECOVERY=1 ;;
    *) echo 'K2RT42_Q8_RECOVERY must be 0 or 1' >&2; exit 2 ;;
esac
test -f "$plan/plan.inc"
test -f "$lib/$provider"
test ! -e "$lib/$plugin"
test ! -L "$lib/$plugin"
tmp=$(mktemp -d "$lib/.main42-build.XXXXXX")
trap 'rm -f "$tmp/$plugin"; rmdir "$tmp"' EXIT HUP INT TERM
unset LD_PRELOAD LD_LIBRARY_PATH
"${CXX:-c++}" -O3 -std=c++17 -Wall -Wextra -Werror -fPIC -shared -pthread \
    -I"$plan" -I"$private/source/backends/kl1/v04" -I"$private/source/include" \
    -I"$repo/include" -I"$here/../llama" -I"$here/src" \
    $mode_arg "$here/src/resident42.cpp" "$here/src/$dispatcher" "$here/src/pack.cpp" \
    "$here/src/adapter.cpp" "$here/src/iq2s.cpp" "$here/src/halfbound.cpp" \
    "$here/src/iq3xxs.cpp" "$here/src/id18r.cpp" \
    -L"$lib" -l:"$provider" -ldl -Wl,-z,defs -Wl,-z,now '-Wl,-rpath,$ORIGIN' \
    -o "$tmp/$plugin"
readelf -d "$tmp/$plugin" | grep -F "Shared library: [$provider]"
readelf -V "$tmp/$plugin" | grep -Fq 'K2RT_Q414_1.0'
ln "$tmp/$plugin" "$lib/$plugin"
sha256sum "$lib/$plugin"
