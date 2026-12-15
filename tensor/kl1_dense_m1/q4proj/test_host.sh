#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export LC_ALL=C
g++ --version
g++ -std=c++11 -O2 -Wall -Wextra -Werror -ffp-contract=off -fstrict-aliasing \
    -fsanitize=undefined -fno-sanitize-recover=all -DK2RT_ROWS12_HOST -I/src \
    /q4/test_host.cpp -o /out/test_host
python3 -B /q4/test_host.py /out/test_host /out /ref /model
