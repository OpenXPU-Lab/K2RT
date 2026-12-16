#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 1 ]] || { echo 'usage: bash test.sh K2RT_ROOT' >&2; exit 2; }
root=$(realpath "$1")
cd "$(dirname "$0")"
sha256sum -c sources.sha256
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
python3 -IB "$root/examples/main41/native/provider17/stage.py" "$root" "$tmp/provider"
"${CC:-cc}" -std=c11 -Wall -Wextra -Werror -fsyntax-only -x c wide.h
echo 'extern "C" int test46(); int main(){return test46();}' > "$tmp/run.cpp"
"${CXX:-g++}" -std=c++17 -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror \
    -fsanitize=undefined -fno-sanitize-recover=all \
    -I"$tmp/provider/include" -I"$tmp/provider/backends/kl1/v04" \
    "$tmp/run.cpp" wide.cpp mock.cpp -o "$tmp/test"
"$tmp/test"
bash rows-test/test.sh "$root" "$PWD/resident" "$PWD/dispatch"
