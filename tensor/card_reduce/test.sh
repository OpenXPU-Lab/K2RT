#!/usr/bin/env bash
# Use the real Rust owner and planner with a CPU-only XRE/XDNN substitute.
set -euo pipefail
out=$(realpath -m "$1")
rust=$(realpath "$2")
export LD_LIBRARY_PATH="$(dirname "$rust")"
mkdir -p "$out"
cd tensor/card_reduce
g++ -std=c++17 -O3 -Wall -Wextra -Werror reference.cpp -l:libcrypto.so.3 -o "$out/oracle"
"$out/oracle" > "$out/reference.sha256"
cmp reference.sha256 "$out/reference.sha256"
flags=(-std=c++17 -O2 -pthread -Wall -Wextra -Werror -DK2RT_MOCK_REDUCE -I../../include -Imock \
    card.cpp worker.cpp -l:libcrypto.so.3 -L"$(dirname "$rust")" -lk2rt)
g++ "${flags[@]}" api_test.cpp -o "$out/api"
g++ "${flags[@]}" capacity.cpp -o "$out/cli"
g++ "${flags[@]}" -DK2RT_GRAPH_CLI capacity.cpp -o "$out/graph"
"$out/api"
python3 -B test.py "$out/cli"
python3 -B test.py "$out/graph" graph
sha256sum "$rust" reference.sha256 reference.cpp api_test.cpp test.sh test.py mock/xpu/*.h verify.py
