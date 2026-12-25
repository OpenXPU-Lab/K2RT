#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
sample=$(realpath "$1")
cd "$2"
python3 "$src/oracle.py" "$sample" "$PWD" | tee oracle.json
for name in ptq i4; do
    bits=1
    weights="$sample"
    if [[ $name == i4 ]]; then bits=4; weights=repacked-i4.bin; fi
    g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all \
        -DK2RT_HOST_TRANSPORT -DPACKED_BITS="$bits" "$src/check.cpp" -o "/tmp/check-$name"
    "/tmp/check-$name" "$name" "$weights" expected.bin
    "/tmp/check-$name" "$name" "$name.stress" "$name.gold"
done
