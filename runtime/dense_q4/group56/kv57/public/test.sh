#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
lib=$(realpath -e "$1")
cd "$(mktemp -d)"
mkdir -p xpu/kernel
: > xpu/kernel/cluster_header.h
tr -d '\r' < "$lib/kernels/kunlun-kv-max-reduce.xpu" > kunlun-kv-max-reduce.xpu
echo 'acbb9377204722ab6f3e45c572af1a60473e303040283f12384626fc9ac895c8  kunlun-kv-max-reduce.xpu' | sha256sum -c -
"$CXX" -std=c++17 -fno-strict-aliasing -O2 -I. -I"$lib/kernels" "$d/simulate.cpp" -o sim
./sim
