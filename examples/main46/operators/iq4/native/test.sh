#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
test "$#" -eq 4
dense=$1
provider=$2
include=$3
out=$4
mkdir -- "$out"
for opt in 0 3; do
    g++ -std=c++17 -O"$opt" -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all \
        -I"$dense" -I"$provider" -I"$include" "$here/owner.cpp" "$here/check.cpp" -o "$out/check-$opt"
    "$out/check-$opt"
done
