#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export pp=$(cd "$(dirname "$0")" && pwd)
base=$(realpath -e "$1")
root=$(realpath -e "$2")
rd=$(realpath -e "$3")
gg=$(realpath -e "$4")
export CXX=${CXX:-g++}
cd "$(mktemp -d)"
ulimit -c 0
mkdir -p glue roots56 graph
cp "$rd/ggml"/* "$gg/q4-activation-share.inc" glue/
for dir in graph roots56;do cp -r "$base/$dir/public" "$dir/";done
cmp "$pp/pp-graph.inc" glue/k2rt-pp-graph.inc
cmp "$pp/pp-stats.inc" glue/k2rt-pp-stats.inc
cat >>roots56/public/sim.sh <<'END'
python3 -IB "$pp/sim.py" "$layer"
"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -pthread -I. -I"$layer" -I"$root/include" -I"$gg" -I"$pp" pp.cpp -o linked
./linked 2>test.log || { tail -10 test.log;exit 1; }
END
bash roots56/public/sim.sh glue "$rd/dense" "$root"
