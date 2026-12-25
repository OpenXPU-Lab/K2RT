#!/bin/bash
# Invoked by the machine owner from a new output folder.
set -euo pipefail
umask 077
base=$(dirname "$(realpath "$0")")
(
  cd "$base"
  sha256sum -c SHA256SUMS
)
venv="${K2RT_FRAMEWORK_VENV:?set K2RT_FRAMEWORK_VENV}"
model="${K2RT_QWEN_MODEL_BACKEND:?set K2RT_QWEN_MODEL_BACKEND}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LD_LIBRARY_PATH="$base:${LD_LIBRARY_PATH:?}:$venv/lib/python3.10/site-packages/torch/lib"
unset PYTHONPATH
if env | grep -Eq '^(K2RT_MOCK|K2RT_TEST_|LD_PRELOAD=)'; then
    echo "unexpected test or loader settings" >&2
    exit 1
fi
"$venv/bin/python" -Bs "$base/frameworks/torch/run_resident.py" "$base/k2rt_torch.so" "$model" "$base/upstream" "$PWD"
"$venv/bin/python" -Bs "$base/frameworks/torch/verify_resident.py" "$PWD"
