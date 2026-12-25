#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export pp57=$(cd "$(dirname "$0")" && pwd)
ffn=$(realpath -e "$1")
shift
tmp=$(mktemp -d)
cp "$ffn"/* "$tmp"
printf '\nimport runpy\nrunpy.run_path("%s/overlay.py",run_name="__main__")\n' "$pp57" >>"$tmp/overlay.py"
bash "$tmp/build.sh" "$@"
nm -D "$9/libk2rt_dense_q4.so" | grep ' T k2rt_dense_pp57_scope@@K2RT_DENSE_PP57_1.0'
nm -D "$9/libggml-kunlun.so.0" | grep ' U k2rt_dense_pp57_scope@K2RT_DENSE_PP57_1.0'
