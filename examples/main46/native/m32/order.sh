#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
"${CXX:-g++}" -std=c++17 -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror \
  -fsanitize=undefined -fno-sanitize-recover=all test_order.cpp -o "$tmp/order"
"$tmp/order"
python3 -B test_audit.py
