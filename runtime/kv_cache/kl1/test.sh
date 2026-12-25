#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build only from the public tree and the caller's K2RT Rust library.
set -euo pipefail
if (( $# != 3 )) && { (( $# != 4 )) || [[ $4 != --groups && $4 != --capture ]]; }; then
    echo 'usage: test.sh ROOT RUST_LIB_DIR NEW_OUTPUT [--groups|--capture]' >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(realpath -e "$1")
lib=$(realpath -e "$2")
mkdir -- "$3"
work=$(realpath -e "$3")
ulimit -c 0
unset LD_PRELOAD LD_AUDIT LD_LIBRARY_PATH
export LC_ALL=C
src=$root/runtime/dense_q4
ci=$root/examples/main59/direct_ci
python3 -IB "$ci/prepare.py" prepare "$root" "$work"
python3 -IB "$src/flash/adapt-mock.py" "$src/mock_test.cpp" "$work/dense-mock.cpp"
python3 -IB "$here/mock.py" "$root" "$work" "${@:4}"
python3 -IB "$here/ci-window.py" "$work"
python3 -IB "$here/render.py" "$root" "$work/host" "${@:4}"
cp -L "$lib/libk2rt.so" "$work/libk2rt.so"
cd "$work"
case "${4:-}" in
    --capture) minor=3;;
    --groups) minor=1;;
    *) minor=0;;
esac
cc -std=c11 -Wall -Wextra -Werror -UNDEBUG -I"$root/include" -Ihost -DK2RT_TEST_STACK_MINOR="$minor" -c "$here/abi-test.c"
tests=$root/examples/main60/kv
python3 -IB "$tests/test_kl1_kv60.py"
python3 -IB "$root/examples/main60/gqa/test_kl1_gqa60.py"
block=$root/examples/main61/block
stack=$root/examples/main62/stack
python3 -IB "$stack/tests/test_plan.py" "$root"
cc -std=c11 -Wall -Wextra -Werror -UNDEBUG -I"$root/include" -Ihost -Dmain=check_stack_plan \
    -DK2RT_COMPARE_STACK=1 -c "$block/compare_block61_plan.c" -o stack-compare.o
python3 -IB "$block/test_kl1_block61.py" "$root"
cc -std=c11 -Wall -Wextra -Werror -UNDEBUG -I"$root/include" -Ihost -Dmain=check_block_plan \
    -c "$block/compare_block61_plan.c" -o block-compare.o
cc -std=c11 -Wall -Wextra -Werror -UNDEBUG -I"$root/include" -Ihost -Dmain=check_kv_plan \
    -c "$tests/compare_kv60_plan.c" -o compare.o
cc -std=c11 -Wall -Wextra -Werror -UNDEBUG -I"$root/include" -Ihost -Dmain=sealed_flash_c_probe \
    -c "$root/examples/main59/flash/abi59-test.c" -o abi59.o
for long in 0 1; do
    mode=short
    if ((long)); then mode=long; fi
    python3 -IB "$tests/emit_kv60_cases.py" "$mode" --bindings > host/kv-bindings.inc
    python3 -IB "$root/examples/main60/gqa/emit_gqa60.py" "$root" "$mode" > host/gqa-bindings.inc
    flags=(-std=c++17 -O2 -Wall -Wextra -Werror -UNDEBUG -pthread -DK2RT_LONG59_V2=$long
           -I"$root/include" -I"$root/runtime/admission" -Ihost -I"$here" -isystem include)
    c++ "${flags[@]}" host/dense_q4.cpp dense-mock.cpp "$root/runtime/native_arena/arena.cpp" \
       abi59.o abi-test.o compare.o block-compare.o stack-compare.o -L. -Wl,-rpath,'$ORIGIN' -lk2rt -o "kv-test-$long"
    ldd -r "$work/kv-test-$long" > "deps-$long.txt"
    if grep -E 'libxpurt|libkunlunk200|libggml|not found|undefined symbol' "deps-$long.txt"; then exit 1; fi
    grep -Fq "$work/libk2rt.so" "deps-$long.txt"
    python3 -IB "$tests/emit_kv60_cases.py" "$mode" > "$mode.tsv"
    "./kv-test-$long" < "$mode.tsv"
    python3 -IB "$block/emit_block61.py" "$mode" --repo "$root" > "$mode-block.tsv"
    "./kv-test-$long" block < "$mode-block.tsv"
    python3 -IB "$stack/emit_stack62.py" "$mode" --repo "$root" > "$mode-stack.tsv"
    "./kv-test-$long" stack < "$mode-stack.tsv"
done
