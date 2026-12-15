#!/usr/bin/env sh
# SPDX-License-Identifier: Apache-2.0
set -eu

here=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
repo=$(realpath "$here/../../..")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
if [ "$#" -eq 0 ]; then
    python3 -IB "$here/provider17/stage.py" "$repo" "$tmp/source"
    headers="$tmp/source"
else
    test "$#" -eq 1
    headers=$(realpath "$1")
fi
python3 -IB "$here/tests/fixture42.py" "$tmp/plan.inc"
cd "$here"
compile() {
    "${CXX:-c++}" -O2 -std=c++17 -Wall -Wextra -Werror -pthread \
        -I"$tmp" -Isrc -I"$repo/include" -I../llama \
        -I"$headers/include" -I"$headers/backends/kl1/v04" "$@"
}
compile src/adapter.cpp src/iq2s.cpp tests/split_adapter42.cpp -o "$tmp/split"
"$tmp/split"
compile src/dispatch.cpp src/pack.cpp src/adapter.cpp src/iq2s.cpp src/halfbound.cpp \
    src/iq3xxs.cpp src/id18r.cpp tests/owner_smoke42.cpp -ldl -o "$tmp/owner"
"$tmp/owner"
compile -DK2RT42_Q8_RECOVERY=1 src/dispatch42_recovery.cpp src/pack.cpp src/adapter.cpp src/iq2s.cpp \
    src/halfbound.cpp src/iq3xxs.cpp src/id18r.cpp tests/owner_smoke42.cpp -ldl -o "$tmp/owner-recovery"
"$tmp/owner-recovery"
compile -fsanitize=undefined tests/recovery_smoke42.cpp -o "$tmp/recovery"
"$tmp/recovery"
printf '%s\n' 'MAIN42 Q8_K zero-equivalence recovery tests pass'
