#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
dir=tensor/kl1_encoder
flags=(-std=c++17 -O2 -fPIC -ffp-contract=off -Wall -Wextra -Werror -DK2RT_MATRIX_HOST)
g++ "${flags[@]}" -DENTRY=matrix_folded -c -x c++ "$dir/folded_sum.xpu" -o "$scratch/folded.o"
g++ "${flags[@]}" -shared "$dir/folded_replay.cpp" "$scratch/folded.o" -o "$scratch/folded.so"
for label in decode multi wide max fold2 fold3 fold4 fold5 fold6 fold7 fold8; do
    python3 -B -m tensor.kl1_encoder.folded_component . "$label" 0 1 unused --host-replay "$scratch/folded.so"
done
