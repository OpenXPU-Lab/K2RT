#!/usr/bin/env bash
set -euo pipefail
out=$1
mkdir "$out"
sha256sum tensor/kl1_panel/{host.cpp,panel.xpu} tensor/kl1_quant/{contract.h,host.cpp,host.h,*.xpu} tensor/kl1_ops/{host.cpp,contract.h,ops.xpu} backends/kl1/v03/{v03.h,plan.c} > "$out/inputs.sha256"
gcc -std=c11 -fPIC -Iinclude -O2 -c backends/kl1/v03/plan.c -o /tmp/plan.o
g++ -std=c++17 -O3 -fopenmp -ffp-contract=off -fPIC -shared -Wl,-z,defs tensor/kl1_ops/host.cpp tensor/kl1_quant/host.cpp tensor/kl1_panel/host.cpp /tmp/plan.o -l:libcrypto.so.3 -o /tmp/graph.so
python3 -B -m examples.kl1_graph.replay /weights.gguf /evidence/graph /tmp/graph.so /prior/float64 "$out" --panel
python3 -B tensor/kl1_panel/compare.py "$out" /evidence/numerics_final/graph
sha256sum -c "$out/inputs.sha256"
