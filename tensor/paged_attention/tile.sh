#!/bin/bash
set -euo pipefail
src=$PWD
mkdir /tmp/tile
python3 -B tile.py /tmp/tile
cd /tmp/tile
g++ -I"$src" -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -DK2RT_HOST_TRANSPORT \
    -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie check.cpp -o /tmp/check
/tmp/check
cmp /replay/result.bin /out/actual.f32
cp attention.xpu /out/six.xpu
bash kernel.sh
