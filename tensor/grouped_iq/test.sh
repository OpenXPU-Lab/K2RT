#!/bin/bash
set -euo pipefail
sha256sum emulate.cpp project.xpu /replay/*.bin
g++ -std=c++17 -Wall -Wextra -Werror -O2 -ffp-contract=off -fsanitize=undefined -fno-sanitize-recover \
    -DK2RT_HOST_TRANSPORT -DIQ_TEST emulate.cpp -o /tmp/check
/tmp/check
