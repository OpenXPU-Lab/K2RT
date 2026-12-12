#!/bin/bash
set -euo pipefail
umask 077
d=$(realpath "$(dirname "$0")")
mkdir -m 700 cache
export HOME="$PWD/cache" TMPDIR="$PWD/cache" XDG_CACHE_HOME="$PWD/cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="${K2RT_FRONTEND_PYTHONPATH:?set K2RT_FRONTEND_PYTHONPATH}"
export LD_LIBRARY_PATH="$d:$LD_LIBRARY_PATH"
case "$1" in
    auto|quota) script=check.py ;;
    shared|replicas|background|fixed|eager) script=parallel.py ;;
    *) exit 2 ;;
esac
exec "${K2RT_FRAMEWORK_VENV:?set K2RT_FRAMEWORK_VENV}"/bin/python -Bs "$d/$script" "$d" "$d/libk2rt-ort-card.so" "$1" "$2"
