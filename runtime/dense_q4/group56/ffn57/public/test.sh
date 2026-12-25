#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# args: extracted HPC56 base, K2RT source root, FFN57 rendered d, original GGML kunlun dir
set -euo pipefail
export d57=$(cd "$(dirname "$0")" && pwd)
base=$(realpath -e "$1")
root=$(realpath -e "$2")
rd=$(realpath -e "$3")
gg=$(realpath -e "$4")
export CXX=${CXX:-g++}
export q="$base/queue56/public"
cd "$(mktemp -d)"
ulimit -c 0
bash "$q/test.sh"
mkdir -p glue roots56 graph
cp "$rd/ggml"/* "$gg/q4-activation-share.inc" glue/
for dir in graph roots56;do cp -r "$base/$dir/public" "$dir/";done
for pair in "native.inc:ffn57.inc" "k2rt_ffn57.h:k2rt_ffn57.h";do
    cmp "$d57/${pair%:*}" "$rd/dense/${pair#*:}"
done
cmp "$d57/graph.inc" glue/k2rt-ffn57.inc
cmp "$d57/stats.inc" glue/k2rt-branch.inc
cat >>roots56/public/sim.sh <<'END'
python3 -IB "$d57/lifetime.py" "$q" queue57.inc
python3 -IB "$d57/connect.py" "$layer" "$q"
"$CXX" -std=c++17 -DK2RT_KUNLUN_FFN57_LIVE=1 -O2 -Wall -Wextra -Werror -pthread -I. -I"$layer" -I"$root/include" -I"$gg" -I"$q" -I"$d57" connected.cpp -o linked
./linked 2>test.log || { tail -10 test.log;exit 1; }
END
bash roots56/public/sim.sh glue "$rd/dense" "$root"
