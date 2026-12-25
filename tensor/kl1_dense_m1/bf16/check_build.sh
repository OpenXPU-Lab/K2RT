#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export LC_ALL=C
g++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -fstrict-aliasing \
    -fsanitize=undefined -fno-sanitize-recover=all -DK2RT_ROWS12_HOST -I/src \
    /candidate/check.cpp -o /out/check
/out/check /candidate | tee /out/host.tsv
bash /candidate/build_kl1.sh
