#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
base=$(realpath -e "$1")
root=$(realpath -e "$2")
kl=$(realpath -e "$3")
rust=$(realpath -e "$4")
out=$(realpath -e "$5")
cd "$(mktemp -d)"
cp "$base"/{ffn56.hpp,bench.cpp,mock.cpp,build.sh} .
cp "$d"/{qkv56.hpp,views56.hpp,mockq.cpp,layout_test.cpp} .
sha256sum -c - <<'SHA'
da9c28670361a03969e88765910007157a89118ef645a6e6aabaedee90b539f9  bench.cpp
647c753222ddd9170da38c4419a8a147db6fa6c0aa6648fec9d86e123fa6ef25  mock.cpp
SHA
git apply --check "$d/qkv56.patch"
git apply "$d/qkv56.patch"
bash build.sh "$root" "$kl" "$rust" "$out"
sed -i '/^int main()/,$d' mock.cpp
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -pthread -ffp-contract=off -isystem "$kl/include")
"$CXX" "${flags[@]}" mockq.cpp -o mockq
./mockq
export LD_LIBRARY_PATH="$kl/lib:$XDNN/so:$XRE/lib64"
"$CXX" "${flags[@]}" layout_test.cpp -L"$kl/lib" -lkunlunk200 -o views
./views
