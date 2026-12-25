#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
base=$(realpath -e "$1")
root=$(realpath -e "$2")
kl=$(realpath -e "$3")
rust=$(realpath -e "$4")
out=$(realpath -e "$5")
for op in ffn qkv;do
    cd "$(mktemp -d)"
    cp "$base"/public/{ffn56.hpp,bench.cpp,build.sh} .
    cp "$base"/gqa/public/qkv56.hpp .
    cp "$base"/v11/public/chain56.hpp .
    cp "$base"/capture/public/adapt.py "$base"/duo/public/groups.py .
    if [ "$op" = qkv ];then git apply "$base/gqa/public/qkv56.patch";fi
    python3 -B groups.py "$op"
    python3 -IB "$d/bench.py" "$op"
    mkdir "$out/$op";cp bench.cpp "$out/$op/"
    bash build.sh "$root" "$kl" "$rust" "$out/$op"
done
