#!/usr/bin/env bash
set -euo pipefail
g++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -DK2RT_HOST_TRANSPORT -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie check.cpp -o /tmp/check
/tmp/check
python3 -B verify.py /capture /out/actual.f32 |tee /out/verify.json
sha256sum attention.xpu paged.hpp emulate.cpp check.cpp check.sh /out/actual.f32
