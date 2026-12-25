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
cp "$base"/public/{ffn56.hpp,bench.cpp,build.sh} .
cp "$base"/gqa/public/qkv56.hpp .
cp "$base"/v11/public/chain56.hpp .
cp "$base"/capture/public/adapt.py "$base"/duo/public/groups.py .
python3 -IB -c 'import sys,runpy; sys.path.insert(0,"."); runpy.run_path("groups.py",run_name="__main__")' ffn
python3 -IB "$base/queue56/public/bench.py" ffn
python3 -IB "$d/bench.py"
sed -i 's/ffnqueue56/ffncheck57/g' build.sh
mkdir "$out/ffn"
cp bench.cpp "$out/ffn/"
bash build.sh "$root" "$kl" "$rust" "$out/ffn"
