#!/usr/bin/env bash
# Host source differential only. No device SDK is linked.
set -euo pipefail
out=${1:?output directory}
mkdir "$out"
sha256sum tensor/kl1_quant/{contract.h,host.cpp,host.h,*.xpu} tensor/kl1_ops/{host.cpp,contract.h,ops.xpu} backends/kl1/v03/{v03.h,plan.c} > "$out/inputs.sha256"
gcc -std=c11 -fPIC -Iinclude -O2 -c backends/kl1/v03/plan.c -o /tmp/plan.o
g++ -std=c++17 -O3 -fopenmp -ffp-contract=off -fPIC -shared -Wl,-z,defs tensor/kl1_ops/host.cpp tensor/kl1_quant/host.cpp /tmp/plan.o -l:libcrypto.so.3 -o /tmp/graph.so
for arm in graph last single full; do
    folder="$out/$arm"
    mkdir "$folder"
    graph="$arm"
    flags=()
    if [[ "$arm" == full ]]; then
        graph=graph
        flags+=(--full)
    fi
    python3 -B -m examples.kl1_graph.replay /weights.gguf "/evidence/$graph" /tmp/graph.so /prior/float64 "$folder" "${flags[@]}"
done
python3 -B -m examples.kl1_graph.compare "$out"
sha256sum -c "$out/inputs.sha256"
