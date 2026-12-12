#!/usr/bin/env bash
set -euo pipefail
gcc -std=c11 -fPIC -Iinclude -O2 -c backends/kl1/v03/plan.c -o /tmp/plan.o
g++ -std=c++17 -O3 -fopenmp -ffp-contract=off -fPIC -shared -Wl,-z,defs tensor/kl1_ops/host.cpp tensor/kl1_quant/host.cpp tensor/kl1_panel/host.cpp /tmp/plan.o -l:libcrypto.so.3 -o /tmp/mixed.so
python3 -B -m examples.kl1_graph.mixed "$@"
