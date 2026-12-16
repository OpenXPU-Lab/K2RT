#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run in a MAIN46 checkout. Argument 1 names a writable scratch directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
op=$(dirname "$here")
root=$(cd "$here/../../../.." && pwd)
out=$1
mkdir "$out"
export PYTHONPATH="$root:$op/middle:$op/gdn46:$op/w5:$op/w13ew:$here"
flags=(-std=c++17 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all)
g++ "${flags[@]}" -O2 "$here/pack.cpp" "$here/test_pack.cpp" -o "$out/pack"
"$out/pack"
for opt in 0 3; do
    g++ "${flags[@]}" -O"$opt" "$here/test_normal.cpp" -o "$out/test-$opt"
    "$out/test-$opt"
done
python3 -IB "$here/check_dma.py" > "$out/dma.json"
python3 -IB "$here/check_schedule.py" > "$out/schedule.json"
# Run test_moments.py separately with NumPy for the FP32 oracle.
python3 -B "$here/test_plan46b.py" > "$out/plans.json"
if (( $# == 2 )); then
    python3 -IB "$here/verify_link.py" "$root" "$2" > "$out/link.json"
    python3 -IB "$here/verify_roles.py" "$root" "$2" > "$out/roles.json"
    python3 -B "$here/test_abi.py" "$2" > "$out/abi.json"
fi
echo "PASS offline host checks"
