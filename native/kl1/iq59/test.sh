#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
d=$(CDPATH= cd "$(dirname "$0")" && pwd)
repo=$1
tmp=$(mktemp -d)
trap 'rm -f "$tmp/shape" "$tmp/test" "$tmp/handoff"; rmdir "$tmp"' EXIT
python3 -IB "$d/test.py" "$repo" "$tmp/shape"
c++ -std=c++17 -O0 -g0 -Wall -Wextra -Werror -pedantic -I"$repo/native/kl1/iq59" -I"$repo/native/kl1/iq58" "$d/test.cpp" -o "$tmp/test"
"$tmp/test" "$tmp/shape"
c++ -std=c++17 -O0 -g0 -Wall -Wextra -Werror -pedantic "$d/handoff/test.cpp" -o "$tmp/handoff"
"$tmp/handoff"
