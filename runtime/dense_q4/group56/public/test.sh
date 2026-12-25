#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
"${CXX:-g++}" -std=c++17 -Wall -Wextra -Werror -pthread -O2 -ffp-contract=off -isystem "$1/include" "$d/mock.cpp" -o "$2"
"$2"
