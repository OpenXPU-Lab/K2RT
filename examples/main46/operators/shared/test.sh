#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 1 ]] || { echo 'usage: bash test.sh K2RT_ROOT' >&2; exit 2; }
repo=$(realpath "$1")
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
python3 -IB "$repo/examples/main41/native/provider17/stage.py" "$repo" "$tmp/provider"
cd "$here"
gcc -std=c11 -Wall -Wextra -Werror -fsyntax-only -x c shared.h
echo 'extern "C" int test46(); int main(){return test46();}' > "$tmp/start.cpp"
for opt in 0 3; do
    g++ -std=c++17 -O"$opt" -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
        -fsanitize=undefined -fno-sanitize-recover=all -I"$tmp/provider/include" \
        -I"$tmp/provider/backends/kl1/v04" shared.cpp mock.cpp "$tmp/start.cpp" -o "$tmp/check"
    "$tmp/check"
done
