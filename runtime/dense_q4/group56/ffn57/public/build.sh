#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export ffn57=$(cd "$(dirname "$0")" && pwd)
base=$(realpath -e "$1")
shift
tmp=$(mktemp -d)
mkdir -p "$tmp"/{roots56,graph}
for dir in roots56 graph;do cp -r "$base/$dir/public" "$tmp/$dir/";done
b="$tmp/roots56/public/build.sh"
echo "48dcbbaefd15951994f253e5d2a46a4d17605f1c5472e4d9c31c59df6e2ac08b  $b" | sha256sum -c -
sed -i '/python3 -IB .*overlay.py/a\python3 -IB "$ffn57/overlay.py" "$g" "$src"' "$b"
bash "$b" "$@"
nm -D "$8/libk2rt_dense_q4.so" | grep ' T k2rt_dense_ffn57_run@@K2RT_DENSE_FFN57_1.0'
nm -D "$8/libggml-kunlun.so.0" | grep ' U k2rt_dense_ffn57_run@K2RT_DENSE_FFN57_1.0'
