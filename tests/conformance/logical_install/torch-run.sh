#!/bin/bash
set -euo pipefail
umask 077
d=$(dirname "$(realpath "$0")")
venv="${K2RT_FRAMEWORK_VENV:?set K2RT_FRAMEWORK_VENV}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export LD_LIBRARY_PATH="$d:$LD_LIBRARY_PATH:$venv/lib/python3.10/site-packages/torch/lib"
unset PYTHONPATH
exec "$venv/bin/python" -Bs "$d/torch/check_card.py" "$d/k2rt_torch.so" "$@"
