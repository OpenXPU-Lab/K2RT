#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
kv=$(realpath -e "$1")
lib=$(realpath -e "$2")
cd "$(mktemp -d)"
mkdir -p xpu/kernel
: > xpu/kernel/cluster_header.h
sed '/^int main()/,$d' "$kv/simulate.cpp" > sim.inc
"$CXX" -std=c++17 -O2 -fno-strict-aliasing -I. -I"$kv" -I"$lib/kernels" "$d/long.cpp" -o sim
./sim
