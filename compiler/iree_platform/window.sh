#!/bin/bash
# Only the machine window owner may run this in a new output directory.
set -euo pipefail
umask 077
base=$(dirname "$(realpath "$0")")
(cd "$base" && sha256sum --check --strict SHA256SUMS)
venv="${K2RT_FRAMEWORK_VENV:?set K2RT_FRAMEWORK_VENV}"
model="${K2RT_QWEN_MODEL_BACKEND:?set K2RT_QWEN_MODEL_BACKEND}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LD_LIBRARY_PATH="$base:${LD_LIBRARY_PATH:?}:$venv/lib/python3.10/site-packages/torch/lib"
unset PYTHONPATH
if env | grep -Eq '^(K2RT_MOCK|K2RT_TEST_|LD_PRELOAD=)'; then
    echo "unexpected test or loader settings" >&2
    exit 1
fi
"$venv/bin/python" -Bs "$base/compiler/iree_platform/run.py" "$base" "$model" "$base/upstream" "$PWD"
"$venv/bin/python" -Bs "$base/compiler/iree_platform/replay.py" "$PWD" sdk "$base" > verified.json
cat verified.json
