#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
root=$(realpath "$1")
scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
cd tensor/kl1_encoder
flags=(-std=c++17 -O2 -fPIC -ffp-contract=off -Wall -Wextra -Werror -DK2RT_MATRIX_HOST)
g++ "${flags[@]}" -DENTRY=triple_scan -DK2RT_MATRIX_MODE=1 -c -x c++ encode.xpu -o "$scratch/scan.o"
g++ "${flags[@]}" -DENTRY=triple_encode -c -x c++ encode_triple.xpu -o "$scratch/triple.o"
g++ "${flags[@]}" -DENTRY=triple_sum -c -x c++ sum_six.xpu -o "$scratch/six.o"
g++ "${flags[@]}" -shared triple_replay.cpp "$scratch/"{scan,triple,six}.o -o "$scratch/triple.so"
cd ../..
shift
for label in "$@"; do
    python3 -B -m tensor.kl1_encoder.triple_component "$root" "$label" 0 1 unused --host-replay "$scratch/triple.so"
done
