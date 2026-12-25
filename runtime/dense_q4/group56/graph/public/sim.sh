#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Input 1: ggml/src/ggml-kunlun after K2RT bridge patch.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
gg=$(realpath -e "$1")
layer=$(realpath -e "$2")
root=$(realpath -e "$3")
cd "$(mktemp -d)"
python3 -IB - "$gg" <<'PY'
import sys
from pathlib import Path
from hashlib import sha256
g=Path(sys.argv[1])
a=(g/'q4-activation-share.inc').read_text()
s=(g/'ggml-kunlun.cpp').read_text()
b=(g/'k2rt-dispatch.inc').read_text()
def cut(s,l,r):
    if s.count(l)!=1: raise ValueError(l)
    return s[s.index(l):s.index(r,s.index(l))]
print('activation_source',sha256(a.encode()).hexdigest())
Path('activation-fragment.inc').write_text(
    cut(s,'struct ActivationShare {','bool pp_w8_neox_active')+
    'struct backend_context { int id=0; ActivationShare activation; K2Bridge common; };\n'+
    cut(a,'bool activation_share_enabled()', 'bool activation_matmul(')+
    cut(a,'struct ActivationGraphScope {','struct ActivationMatmulScope {')+
    cut(b,'static k2rt_dense_span_v1 k2_span(', '// No speculative retries.'))
PY
"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -I. -I"$layer" -I"$root/include" "$d/sim.cpp" -o sim
./sim
