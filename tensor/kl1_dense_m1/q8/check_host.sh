#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
c++ -std=c++17 -O3 -Wall -Wextra -Werror -ffp-contract=off -I/src/host /src/check.cpp -o /out/check
for step in 1 2 3; do
    echo "t02-step$step"
    for row in '256 8192 hc-up' '512 2048 shared-down' '2048 512 shared-gate' '2048 512 shared-up'; do
        read -r k n op <<< "$row"
        /out/check "$k" "$n" "/fixtures/$op-w.q8_0" "/fixtures/step$step/$op-x.q8_0" "/fixtures/step$step/$op-ordered.f32"
    done
done
