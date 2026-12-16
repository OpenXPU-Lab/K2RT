#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
op="$here/operators"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export PYTHONPATH="$root:$op/middle:$op/gdn46:$op/w5:$op/w13ew"
bash "$here/native/test.sh" "$root"
bash "$op/shared/test.sh" "$root"
bash "$op/qsa/test.sh"
python3 -IB "$root/examples/main41/native/provider17/stage.py" "$root" "$tmp/p"
bash "$op/iq4/native/test.sh" "$root/examples/main45/operators/dense" "$tmp/p/backends/kl1/v04" "$tmp/p/include" "$tmp/iq"
bash "$op/gdn46/build_host.sh" "$tmp/p/backends/kl1/v04" "$tmp/p/include" "$root/include" "$tmp/gdn"
python3 -IB "$op/middle/verify_precision.py"
python3 -B "$op/middle/test_middle.py"
python3 -B "$op/gdn46/test_compose.py"
python3 -B "$op/middle/test_q5_w8.py"
python3 -B "$op/w5/test_pairs.py"
python3 -B "$op/w13_out/test_out_plan.py"
python3 -B "$op/w5/test_plan.py" > "$tmp/plans.json"
"${CXX:-g++}" -std=c++17 -O3 -fPIC -shared "$op/w5/pack.cpp" -o "$tmp/q5.so"
python3 -B "$op/w5/test_pack.py" "$tmp/q5.so"
bash "$root/native/kl1/build.sh" "$root" "$tmp/weights"
bash "$op/hc/test.sh" "$root"
python3 -IB "$op/hc/verify50.py"
bash "$op/txn/test.sh" "$root"
python3 -B "$op/w13ew/test_w13ew.py"
bash "$op/iq4ew/native/test.sh" "$root/examples/main45/operators/dense" "$tmp/p/backends/kl1/v04" "$tmp/p/include" "$tmp/ew"
python3 -B "$op/iq4ew/check_manifest.py"
python3 -B "$op/iq4ew/test_routes.py"
python3 -IB "$here/quality/test.py"
python3 -B "$here/verify.py"
python3 -B "$here/quality/prefix_test.py"

python3 -IB "$here/quality/verify_live.py"
