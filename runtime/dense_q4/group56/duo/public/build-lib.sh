#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build in an isolated temp tree using the parent FIRST56 double build.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
caps="$d/../../capture/public"
python3 -IB "$d/audit.py" "$1" "$2"
build=$(mktemp -d)
cp "$caps"/{build-lib.sh,provider.py,first56.inc} "$build/"
cp "$d"/{extend.py,duo56.inc} "$build/"
sed -i '/python3 -IB .*provider.py/a\    python3 -IB "$d/extend.py"' "$build/build-lib.sh"
grep -Fq 'python3 -IB "$d/extend.py"' "$build/build-lib.sh"
bash "$build/build-lib.sh" "$@"
grep -Fq 'common_q4_duo56_count' "$5/a/k200.h"
