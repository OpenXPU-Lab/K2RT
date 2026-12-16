#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 2 ]] || { echo 'usage: host_test.sh NORMAL_MODE ABI_TREE' >&2; exit 2; }
normal=$(realpath "$1")
abi=$(realpath "$2")
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
for mode in lane canonical; do
    python3 -B "$here/prepare.py" "$mode" "$normal" "$tmp/$mode" --host-only
    bash "$here/check.sh" "$abi" "$tmp/$mode"
done
