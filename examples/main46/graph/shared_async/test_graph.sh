#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
if [[ $# != 2 ]]; then
    echo 'usage: test_graph.sh STAGED_LLAMA_SOURCE GGML_BUILD' >&2
    exit 2
fi
src=$(realpath -- "$1")
lib=$(realpath -- "$2/bin")
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
temporary=$(mktemp -d)
trap 'rm -r -- "$temporary"' EXIT
cp -- "$here/shared-async46.h" "$here/test_graph.cpp" "$temporary"
cp -- "$here/mock-hc.h" "$temporary/hc-shared46.h"
"${CXX:-g++}" -std=c++17 -O2 -pthread -Wall -Wextra -Werror \
    -I"$src/ggml/include" "$temporary/test_graph.cpp" \
    -L"$lib" -lggml -lggml-cpu -lggml-base -o "$temporary/test"
LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$temporary/test"
python3 -IB -m unittest discover -s "$here" -p test_account.py
