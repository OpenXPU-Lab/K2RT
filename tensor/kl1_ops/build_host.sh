#!/usr/bin/env bash
set -euo pipefail
out=${1:?output shared library}
mode=${2:-parallel}
here=$(cd "$(dirname "$0")" && pwd)
flags=(-std=c++11 -O3 -ffp-contract=off -Wall -Wextra -Werror)
case "$mode" in
    parallel) flags+=(-fopenmp) ;;
    sequential) ;;
    audit) flags+=(-DK2RT_V03_DMA_AUDIT=1) ;;
    *) echo "unknown host compiler mode: $mode" >&2; exit 1 ;;
esac
"${CXX:-g++}" "${flags[@]}" -fPIC -shared "$here/host.cpp" -o "$out"
