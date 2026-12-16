#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
graph53=$(realpath "${1:?MAIN53 graph source directory required}")
tmp=$(mktemp -d)
trap 'rm -f -- "$tmp/test"; rmdir -- "$tmp"' EXIT
printf '%s  %s\n' 27f38947f3a277bbb5e9ada00fed74e78d981f1174a41f8a75a0a7577aceb41f "$graph53/regroup53.h" |
  sha256sum -c
"${CXX:-g++}" -I"$graph53" -std=c++17 -O2 -Wall -Wextra -Werror \
  -fsanitize=undefined -fno-sanitize-recover=all "$here/test.cpp" -o "$tmp/test"
"$tmp/test"
