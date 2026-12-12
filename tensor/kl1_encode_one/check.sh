#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
root=$(realpath "$1")
scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
dir=tensor/kl1_encode_one
flags=(-std=c++17 -O2 -fPIC -ffp-contract=off -Wall -Wextra -Werror -DK2RT_MATRIX_HOST)
g++ "${flags[@]}" -DENTRY=encode_stock -DK2RT_ONE_ROUND_BITS=0 -c -x c++ "$dir/encode_one.xpu" -o "$scratch/stock.o"
g++ "${flags[@]}" -DENTRY=encode_bits -DK2RT_ONE_ROUND_BITS=1 -c -x c++ "$dir/encode_one.xpu" -o "$scratch/bits.o"
g++ "${flags[@]}" -shared "$dir/host.cpp" "$scratch/"{stock,bits}.o -o "$scratch/one.so"
python3 -B -m tensor.kl1_encode_one.component "$root" --host-replay "$scratch/one.so"
