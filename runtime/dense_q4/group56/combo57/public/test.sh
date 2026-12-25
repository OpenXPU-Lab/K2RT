#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(realpath -e "$1")
root=$(realpath -e "$2")
rd=$(realpath -e "$3")
gg=$(realpath -e "$4")
ffn=$(realpath -e "$5")
pp=$(realpath -e "$6")
python3 -IB "$here/test.py" "$ffn" "$pp"
bash "$ffn/test.sh" "$base" "$root" "$rd" "$gg"
bash "$pp/test.sh" "$base" "$root" "$rd" "$gg"
nm -D "$rd/libk2rt_dense_q4.so" |grep ' T k2rt_dense_ffn57_run@@K2RT_DENSE_FFN57_1.0'
nm -D "$rd/libk2rt_dense_q4.so" |grep ' T k2rt_dense_pp57_scope@@K2RT_DENSE_PP57_1.0'
python3 -IB - "$rd/ggml/ggml-kunlun.cpp" <<'PY'
from pathlib import Path
import sys
s=Path(sys.argv[1]).read_text()
positions=[]
for k in ("ActivationGraphScope activation_scope(c,graph);","ScopePP57 pp_scope(c->common);",
          "Users57 readers(","if(k2f_execute(c,graph,i,t,readers))continue;",
          "if(k2p_execute(c,t))continue;","if(k2g_execute(c,graph,i,t))continue;"):
    if s.count(k)!=1:raise ValueError(k)
    positions.append(s.index(k))
if positions!=sorted(positions):raise ValueError("graph precedence")
PY
cd "$(mktemp -d)"
ulimit -c 0
cat > switches.cpp <<'CPP'
#include <cstring>
#include <cstdio>
#include <cstdlib>
#define GGML_ASSERT(x) do {if(!(x)) std::abort();} while (0)
#include "k2rt-branch.inc"
#include "k2rt-pp-stats.inc"
int main(int argc,char **argv){
    if(argc!=4)return 2;
    Branch57 f{};
    PP57 p{};
    f.setup(std::atoi(argv[1]));
    p.setup(std::atoi(argv[1]));
    if(f.mode!=std::strtoul(argv[2],nullptr,10) || p.enabled!=std::atoi(argv[3]))return 3;
    f.finish(); p.finish();
}
CPP
g++ -std=c++17 -Wall -Wextra -Werror -I"$rd/ggml" switches.cpp -o switches
unset K2RT_KL1_FFN57 K2RT_KL1_PP57
./switches 2 0 0 2>receipt
test ! -s receipt
for mode in 0 split-live tail-live; do
    n=0
    if [[ $mode == split-live ]]; then n=3; fi
    if [[ $mode == tail-live ]]; then n=4; fi
    for pp in 0 1; do
        export K2RT_KL1_FFN57=$mode K2RT_KL1_PP57=$pp
        ./switches 1 0 0 2>receipt
        test ! -s receipt
        ./switches 2 "$n" "$pp" 2>receipt
        test "$(wc -l <receipt)" -eq "$((pp+(n>0)))"
    done
done
echo 'PASS combined stats setup, graph order, exported versions. device=0'
