#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Linux x86-64. Optional arguments are the W5 and SIMD admitted directories.
set -euo pipefail
if (( $# != 0 && $# != 2 )); then
    echo "usage: bash verify_host.sh [W5_ADMITTED SIMD_ADMITTED]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
op=$(dirname "$here")
root=$(cd "$here/../../../.." && pwd)
out=$(mktemp -d)
export PYTHONPATH="$root:$op/middle:$op/gdn46:$op/w5:$op/w13ew:$here"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -ffp-contract=off -DK2RT_ROWS12_HOST -I"$root" \
    -fsanitize=undefined -fno-sanitize-recover=all "$op/gdn46/test_small.cpp" -o "$out/small"
"$out/small"
(cd "$here" && bash test_host.sh)
python3 -B "$op/gdn46/test_compose.py"
python3 -B "$op/w5/test_pairs.py"
python3 -B "$op/w5/test_plan.py" > "$out/plans.json"
python3 -IB - "$out/plans.json" "$op" <<'PY'
import csv, hashlib, json, pathlib, sys
paths = pathlib.Path(sys.argv[2])
plans = json.loads(pathlib.Path(sys.argv[1]).read_bytes())
assert len(set(x['layer'] for x in plans)) == len(plans) == 30
assert sum(x['launches'] for x in plans) == 331 and all(x['waits']==1 for x in plans)
pins = json.loads((paths/'gdn46/small.json').read_bytes())
shared = []
for group in ('gdn46','w5'):
    manifest = (paths/group/'images.csv').read_bytes()
    digest = hashlib.sha256(manifest).hexdigest()
    assert digest == pins[('gdn' if group=='gdn46' else 'w5')+'_manifest']
    assert digest in (paths/group/'build_kernels.sh').read_text()
    if group == 'gdn46':
        assert digest in (paths/group/'chain.h').read_text()
    row, = [r for r in csv.DictReader(manifest.decode().splitlines()) if r['role']=='d46ba']
    shared.append(row)
assert shared[0] == shared[1] and shared[0]['loader_sha256'] == pins['pins']['admitted/d46ba.bin']
print('PASS shared BF16 identity and 30 Native17 plans')
PY
python3 -B "$here/test_fold46b.py"
if (( $# == 2 )); then
    python3 -B "$here/test_binding.py" "$1" "$2"
fi
