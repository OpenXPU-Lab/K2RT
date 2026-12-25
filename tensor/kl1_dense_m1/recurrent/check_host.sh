#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
c++ -std=c++17 -O3 -Wall -Wextra -Werror -ffp-contract=off -I/src/host /src/check.cpp -o /out/check
/out/check /fixtures /out > /out/metrics.tsv
