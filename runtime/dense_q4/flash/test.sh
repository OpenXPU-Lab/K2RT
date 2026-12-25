#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Header-only SDK inputs. Both test executables supply CPU Common and XRE mocks.
set -euo pipefail
if (( $# != 6 )); then
    echo 'usage: bash test.sh K2RT_ROOT FLASH_PUBLIC COMMON_INCLUDE XRE_INCLUDE RUST_SO NEW_OUTPUT' >&2
    exit 2
fi
local_dir=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(realpath -e "$1"); flash=$(realpath -e "$2"); common=$(realpath -e "$3"); xre=$(realpath -e "$4")
rust=$(realpath -e "$5"); out=$(realpath -m "$6")
mkdir -- "$out"
src=$root/runtime/dense_q4
sha256sum -c --strict <<PINS
0a6a8a68e0fa931cc28eceda0af9bc2e080c3aa3317e51511ee3de28939f4434  $flash/abi59-test.c
012eb4246748ec84b66304440d4dacd4aef68c579c3976f1a7b351c1a98d0d9b  $src/mock_test.cpp
PINS
python3 -IB "$local_dir/render.py" "$root" "$flash" "$out/source"
python3 -IB "$local_dir/adapt-mock.py" "$src/mock_test.cpp" "$out/flash-mock.cpp"
cp -L "$rust" "$out/libk2rt.so"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -UNDEBUG -pthread -I"$root/include" -I"$root/runtime/admission"
       -isystem "$common" -isystem "$xre")
link=(-L"$out" -Wl,-rpath,'$ORIGIN' -lk2rt)
arena=$root/runtime/native_arena/arena.cpp
"${CXX:-c++}" "${flags[@]}" "$src/dense_q4.cpp" "$src/mock_test.cpp" "$arena" "${link[@]}" -o "$out/original-test"
"${CC:-cc}" -std=c11 -Wall -Wextra -Werror -UNDEBUG -Dmain=sealed_flash_c_probe -I"$root/include" -I"$out/source" \
    -c "$flash/abi59-test.c" -o "$out/abi59.o"
"${CXX:-c++}" "${flags[@]}" -I"$out/source" -I"$local_dir" "$out/source/dense_q4.cpp" "$out/flash-mock.cpp" \
    "$arena" "$out/abi59.o" "${link[@]}" -o "$out/direct-test"
env -u LD_PRELOAD -u LD_AUDIT LD_LIBRARY_PATH="$out" ldd -r "$out/direct-test" > "$out/mock-link.txt"
if grep -E 'libxpurt|libkunlunk200|libggml|not found|undefined symbol' "$out/mock-link.txt"; then exit 1; fi
env -u LD_PRELOAD -u LD_AUDIT LD_LIBRARY_PATH="$out" "$out/original-test" | tee "$out/original.log"
env -u LD_PRELOAD -u LD_AUDIT LD_LIBRARY_PATH="$out" "$out/direct-test" | tee "$out/direct.log"
