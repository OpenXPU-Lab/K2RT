#!/usr/bin/env bash
# Run with the IREE compiler on PATH. Arguments: scratch output, KL1 image directory.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
out=$(realpath "$1")
iree-compile --version
iree-compile "$src/digits.mlir" --compile-to=stream --iree-hal-target-backends=llvm-cpu --iree-opt-data-tiling=false -o "$out/digits.stream.mlir"
template="$src/../tools/kl1/quant.mlir.in"
python3 "$src/import_stream.py" "$out/digits.stream.mlir" "$template" "$out"
python3 "$src/check_plan.py" "$out/digits.stream.mlir" "$template"
python3 "$src/../tools/kl1/pack.py" "$2" "$out/scheduled" --template "$out/scheduled.mlir.in"
