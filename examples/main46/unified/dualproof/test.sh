#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 5 ]] || {
    echo 'usage: bash test.sh Q6_HEADER KL1_HEADERS PROVIDER_HEADERS BASE_HEADERS NEW_OUTPUT' >&2
    exit 2
}
here=$(dirname "$0")
q6=$1
kl1=$2
provider=$3
base=$4
out=$5
mkdir "$out"
python3 -IB "$here/stage_header.py" "$q6" "$out/q6.hpp"
"${CXX:-g++}" -O2 -std=c++17 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all     -I"$out" -I"$kl1" -I"$provider" -I"$base" "$here/mock.cpp" -o "$out/mock"
K2RT42_Q6_DUALPROOF="$out/marker" "$out/mock" 2>"$out/mock.log"
python3 -IB "$here/test_receipt.py" "$out/mock.log" "$out/mock-public.json"
python3 -IB "$here/convert.py" verify "$out/mock-public.json"
