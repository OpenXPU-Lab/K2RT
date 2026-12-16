#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# = 1 || $# = 2 ]] || { echo 'usage: test.sh K2RT_ROOT [PROJECTED_OVERLAY_ROOT]' >&2; exit 2; }
root=$(realpath "$1")
overlay=$(realpath "${2:-$root}")
here=$(cd "$(dirname "$0")" && pwd)
ops="$overlay/examples/main46/operators"
export PYTHONPATH="$overlay:$root:$ops/w5:$ops/gdn46:$ops/middle:$ops/w13_out:$ops/w13ew"
python3 -B "$here/test_gdn_txn.py" "$ops/w5/geometry.json"
