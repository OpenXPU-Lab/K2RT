#!/usr/bin/env bash
set -euo pipefail
cd /src
out=$(realpath -m "$2")
mkdir -- "$out"
source tools/kl1/build_kernel.sh
init_kl1 "$1"
# Each cold container has an empty /tmp. Keep the IR source path stable.
scratch=/tmp/k2rt-perf-controls
mkdir -- "$scratch"
trap 'rm -r -- "$build_root" "$scratch"' EXIT
src=tensor/perf_controls
python3 -B "$src/generate.py" tensor/kl1_projection_simd_v2/projection.xpu "$scratch/projection.xpu"
cp "$scratch/projection.xpu" "$out/projection.xpu"
sha256sum "$src/generate.py" "$scratch/projection.xpu" tensor/kl1_quant/contract.h
for phase in decode prefill; do
    decode=0
    [[ $phase != decode ]] || decode=1
    for kind in workers16 workers32 reuse decoded dup; do
        cores=16 reuse=0 decoded=0 dup=0
        case $kind in
            workers16) cores=4 ;;
            workers32) cores=8 ;;
            reuse) reuse=1 ;;
            decoded) decoded=1 ;;
            dup) dup=1 ;;
        esac
        entry="${phase}_${kind}"
        build_kl1 "k2rt_ctl_${entry}" "$scratch/projection.xpu" "$out/$entry" -I"/src/$src" \
            -DSIMD_DECODE="$decode" -DPERF_CORES="$cores" -DPERF_REUSE="$reuse" \
            -DPERF_DECODED="$decoded" -DPERF_DUP="$dup"
    done
done
