#!/usr/bin/env bash
# Pure CPU. No external model fetches, KL1 SDK or access to devices required.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dataset=$(realpath "$1")
mkdir -p "$2"
out=$(realpath "$2")
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
iree-compile --version
for d in 3 4 5 6 7 8; do
    dir="$out/d$d"
    mkdir -p "$dir"
    python3 "$here/generate.py" "$d" "$dir/source.mlir"
    iree-compile "$dir/source.mlir" --compile-to=stream --iree-hal-target-backends=llvm-cpu \
        --iree-opt-data-tiling=false -o "$dir/original.mlir"
    python3 "$here/planner.py" "$dir/original.mlir" "$dir"
    python3 "$here/test_plan.py" "$dir/original.mlir"
    for layout in original reused separate; do
        iree-compile --compile-from=stream "$dir/$layout.mlir" --iree-hal-target-backends=llvm-cpu \
            --iree-opt-data-tiling=false -o "$dir/$layout.vmfb" 2>"$dir/$layout.compiler.log" \
            || { cat "$dir/$layout.compiler.log" >&2; exit 1; }
        iree-dump-module "$dir/$layout.vmfb" > "$dir/$layout.dump"
    done
    python3 "$here/evaluate.py" "$dataset" "$dir"
done
