#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(realpath "$here/../../../..")
dev=$(realpath "$root/examples/main46/native/gdn")
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
python3 -IB "$root/examples/main41/native/provider17/stage.py" "$root" "$tmp/provider"
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -Werror -ffunction-sections -fdata-sections -Wl,--gc-sections -fsanitize=undefined -fno-sanitize-recover=all \
    -I"$tmp/provider/include" -I"$tmp/provider/backends/kl1/v04" -I"$dev" \
    "$dev/gdn46_native.cpp" "$here/check_typed.cpp" -o "$tmp/typed"
"$tmp/typed" > "$tmp/typed.txt"
python3 -IB - "$dev/images.json" "$tmp/typed.txt" <<'PY'
import json
from pathlib import Path
import sys
doc=json.loads(Path(sys.argv[1]).read_bytes())
expected=[f'layer {row["layer"]} {row["pd"]} '+ " ".join(map(str,row["base"])) for row in doc["layers"]]
expected.extend(f'arena {pd} '+ " ".join(map(str,b)) for pd,b in enumerate(doc["arena_bytes"]))
if Path(sys.argv[2]).read_text().splitlines()!=expected:
    raise ValueError("typed C++ plan and deployment inventory differ")
PY
python3 -IB -m unittest discover -s "$here" -p test_policy.py
