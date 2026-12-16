#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run from examples/main46/operators/simd46b in a complete K2RT checkout.
set -euo pipefail
out=$(mktemp -d)
root=${K2RT_ROOT:-../../../..}
old=${W5_DIR:-../w5}
flags=(-I"$root" -DK2RT_ROWS12_HOST -std=c++17 -Wall -Wextra -Werror -ffp-contract=off
       -O2 -fPIC -shared -x c++ -fsanitize=undefined -fno-sanitize-recover=all)
g++ "${flags[@]}" -DENTRY=k2rt46_w8_q5_fold_m1 "$old/fold.xpu" host.cpp -o "$out/old.so"
g++ "${flags[@]}" -DENTRY=k2rt46b_w8_q5_simd_m1 fold.xpu host.cpp -o "$out/simd.so"
python3 -IB check_extremes.py "$out/old.so" "$out/simd.so"
