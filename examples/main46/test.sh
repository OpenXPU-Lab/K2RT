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

bash "$here/native/check_gdn.sh" "$root"
bash "$here/native/wide/test.sh" "$root"
bash "$op/simd46b/verify_host.sh"
bash "$op/w13_radix4/verify_host.sh" "$tmp/w13-radix4"
bash "$op/m32/test.sh" "$root"
python3 -IB "$op/m32/verify.py"
bash "$op/qsa/direct/unified/prefill128/test_dispatch.sh"
python3 -IB "$here/unified/verify.py"

"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=undefined -I"$tmp/p/backends/kl1/v04" -I"$tmp/p/include" -I"$root/native/kl1" "$root/native/kl1/test_ordered_chain.cpp" -o "$tmp/check_ordered"
"$tmp/check_ordered"

python3 -IB "$here/unified/rows/test_counter.py"
bash "$here/native/m32/order.sh"
python3 -IB "$here/native/wide/resident/stage.py" "$root" "$here/native/wide/dispatch" "$tmp/m51"
python3 -IB "$here/native/overlap/stage.py" "$tmp/m51" "$tmp/m52"
bash "$here/native/m32/test.sh" "$root" "$tmp/m52" "$tmp/m53"

python3 -B "$here/native/m32/measured/verify.py" "$here/native/m32/measured/records.json" >/dev/null
python3 -B "$here/native/m32/measured/negative.py"
bash "$here/unified/panel512/test.sh" "$op/qsa/direct" "$op/qsa/integration"
python3 -B -m unittest discover -s "$here/graph/shared_async" -p 'test_account.py'

python3 -IB "$here/unified/boundary.py"
bash "$op/q5_lane8/test.sh"
bash "$here/native/selector/test.sh"
python3 -IB "$here/unified/panel512/test_account.py"
python3 -B -m unittest discover -s "$here/unified/strict" -p 'test_gate.py'
python3 -IB "$here/unified/fixed512.py"
python3 -IB "$here/unified/ordered54/measured/verify.py" --negative
bash "$here/unified/dualproof/test.sh" "$root/examples/main45/native/q6.hpp" "$root/native/kl1" "$tmp/p/backends/kl1/v04" "$tmp/p/include" "$tmp/dualproof"
python3 -IB "$here/unified/dualproof/convert.py" verify "$here/unified/dualproof/measured.json"
bash "$here/unified/ordered54/test.sh" "$here/native/m32"
