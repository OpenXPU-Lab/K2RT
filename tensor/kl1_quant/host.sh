#!/usr/bin/env bash
set -euo pipefail
cd /src
model=${1:?read-only GGUF}
out=$(cd "${2:?output directory}" && pwd)
here=tensor/kl1_quant
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
g++ --version
python3 --version
sha256sum "$here/"{host.sh,host.h,host.cpp,contract.h,embedding.xpu,projection.xpu,verify_dma.cpp,verify_real.py}
g++ -std=c++17 -O1 -g -ffp-contract=off -fno-omit-frame-pointer -fno-pie -no-pie \
    -fsanitize=address,undefined -Wall -Wextra -Werror "$here/"{host.cpp,verify_dma.cpp} -o /tmp/quant-dma
ASAN_OPTIONS=halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 /tmp/quant-dma > "$out/dma.jsonl"
g++ -std=c++17 -O3 -fPIC -shared -ffp-contract=off -fopenmp -Wall -Wextra -Werror \
    "$here/host.cpp" -o /tmp/libquant.so
python3 -B "$here/verify_real.py" "$model" /tmp/libquant.so > "$out/real.jsonl"
