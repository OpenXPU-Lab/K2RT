#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
export WHOLE57=$(cd "$(dirname "$0")" && pwd)
t=$(mktemp -d)
cp "$1"/{build.sh,visible57.inc,patch.py,kunlun-kv-max-visible57.xpu} "$t/"
shift
(cd "$t"
sha256sum -c - <<'EOF'
5f201b89ba5d0f3f068b54f2705084b9e3ed9fa748204483d4969754aa618b17  patch.py
efd9d15e55ecdca99ba2ae39dc162ce751570e7f0b232ae4669163685ad4ddbe  build.sh
3c17bc642d8a7fd37dd499c0016e2f7f62f08e5af8d03245020286e492e0ca06  kunlun-kv-max-visible57.xpu
EOF
printf '\nimport runpy\nrunpy.run_path(os.environ["WHOLE57"]+"/extend.py",run_name="__main__")\n' >> patch.py)
bash "$t/build.sh" "$@"
grep -aFq 'K2RT_KL1_KV57_WHOLE' "$6/a/libkunlunk200.so"
