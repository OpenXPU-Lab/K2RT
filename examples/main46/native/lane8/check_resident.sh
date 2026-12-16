#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 4 ]] || { echo 'usage: check_resident.sh ROOT ABI_TREE NORMAL_JOINT_SRC GENERATED_MODE' >&2; exit 2; }
root=$(realpath "$1")
abi=$(realpath "$2")
src=$(realpath "$3")
mode=$(realpath "$4")
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
cp -R "$src/." "$tmp/"
cp "$mode"/native/gdn/{gdn46_data.inc,gdn46_plan.h,gdn_weights.inc,gdn_owner.inc} "$tmp/"
python3 -B - "$tmp/plan.inc" "$mode/tables/plan.json" <<'PY'
import json
from pathlib import Path
import sys

plan, metadata = map(Path, sys.argv[1:])
text = plan.read_text()
m = json.loads(metadata.read_bytes())
for pd in range(2):
    for arena in range(3):
        slot = 21 + 3 * pd + arena
        before = m["original_capacities"][pd][arena]
        after = m["arena_bytes"][pd][arena]
        old = f"{{{slot},{pd},{before}ULL}},"
        if text.count(old) != 1:
            raise ValueError("normal10 pool layout")
        text = text.replace(old, f"{{{slot},{pd},{after}ULL}},")
plan.write_text(text)
PY
"${CXX:-g++}" -I"$root/examples" -I"$root/native/kl1" -I"$root/include" -I"$abi/backends/kl1/v04" -I"$abi/include"         -DK2RT_MOE44_GU=1 -DK2RT52_OVERLAP=1 -DK2RT52_TRACE=0 -O3 -march=haswell -std=c++17         -pthread -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsyntax-only "$tmp/resident.cpp"
