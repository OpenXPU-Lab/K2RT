#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
python3 -IB "$here/synthetic.py" "$tmp/fixtures"
for opt in 0 3; do
    g++-11 -x c++ -std=c++17 "-O$opt" -ffp-contract=off -Wall -Wextra \
        -Werror -Wno-unused-function -Wno-misleading-indentation -fsanitize=undefined -fno-sanitize-recover=all -I"$here/host" -I"$here/kernels" \
        "$here/kernels/kunlun-attention-matmul.xpu" "$here/kernels/kunlun-attention-softmax-fast.xpu" \
        "$here/host/check.cpp" -o "$tmp/check"
    mkdir "$tmp/o$opt"
    "$tmp/check" "$tmp/fixtures" "$tmp/o$opt"
    python3 -IB - "$here" "$tmp/fixtures" "$tmp/o$opt" <<'PY'
from pathlib import Path
import runpy
import sys
root,fixtures,out=map(Path,sys.argv[1:])
qsa=runpy.run_path(str(root/"synthetic.py"))
for arm in (0,1):
    for role in ("scores","prob","y"):
        ref="scores_ref" if role=="scores" else f"{role}{arm}"
        got=(out/f"{role}{arm}.bin").read_bytes()
        print(out.name,arm,role,qsa["analyze"](got,(fixtures/f"{ref}.bin").read_bytes(),role))
PY
done
