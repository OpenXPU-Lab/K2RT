#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
printf '%s\n' \
  '52ae4e88fd7cdcd623bfb523f0fe09e21700729a488a81886f03813edda83055  /qsa/direct/unified/build_graph.sh' \
  'fb70f9cecd75818b88acf2b9bdb51e969b4f61146bc11c802006ac1860448a62  /hc/build_graph.sh' \
  'ce333106650ddc97b6fb901dbd520b6c7c538b4bc1b863173a0458b7650963c7  /qsa/direct/unified/graph.py' |
  sha256sum --strict -c
python3 -IB - <<'PY'
from pathlib import Path
source = Path("/qsa/direct/unified/build_graph.sh").read_text()
anchor = 'base=base.replace(\'grep -Fx k2rt46_top8_rows_v1 "$output/strings.txt"\','
if source.count(anchor) != 1:
    raise ValueError("missing FULL graph compile anchor")
source = source.replace(anchor,
    'base=base.replace(anchor, \'python3 -IB /result/apply_ordered.py /src /graph54 /graph53 "$output/source-delta.txt"\\n\'+anchor)\n'
    + anchor)
Path("/tmp/ordered54-build.sh").write_text(source)
PY
exec bash /tmp/ordered54-build.sh "${1:?new build name required}"
