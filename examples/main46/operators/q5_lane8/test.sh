#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")"
test_dir=$(mktemp -d)
trap 'rm -r -- "$test_dir"' EXIT
for opt in O0 O3; do
    flags=(-std=c++17 "-$opt" -Wall -Wextra -Werror -ffp-contract=off
           -fsanitize=undefined -fno-sanitize-recover=all -DK2RT_ROWS12_HOST -I.)
    g++ "${flags[@]}" -x c++ -DENTRY=lane_encode -c encode.xpu -o "$test_dir/encode.o"
    g++ "${flags[@]}" -x c++ -DENTRY=lane_fold -c fold.xpu -o "$test_dir/fold.o"
    g++ "${flags[@]}" test.cpp "$test_dir/"{encode,fold}.o -o "$test_dir/test"
    "$test_dir/test"
done
