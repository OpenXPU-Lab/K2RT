#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export LC_ALL=C
g++ --version
g++ -x c++ -std=c++11 -O2 -Wall -Wextra -Werror -ffp-contract=off -fstrict-aliasing \
    -fsanitize=undefined -fno-sanitize-recover=all \
    -DDENSE_Q6K_HOST -DENTRY=k2rt_dense_q6k_q8k_m1 /dense/{dense_q6k.xpu,test_host.cpp} -o /out/test_host
python3 -B /dense/test_host.py /out/test_host /out /ref
