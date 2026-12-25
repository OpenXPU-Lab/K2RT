#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
duo="$d/../../duo/public"
caps="$d/../../capture/public"
python3 -IB "$duo/audit.py" "$1" "$2"
build=$(mktemp -d)
cp "$caps"/{build-lib.sh,provider.py,first56.inc} "$build/"
cp "$duo"/{extend.py,duo56.inc} "$d"/{spec.inc,queue56.inc,add.py} "$build/"
sed -i '/python3 -IB .*provider.py/a\    python3 -IB "$d/extend.py"\n    python3 -IB "$d/add.py"' "$build/build-lib.sh"
grep -Fq 'python3 -IB "$d/add.py"' "$build/build-lib.sh"
bash "$build/build-lib.sh" "$@"
nm -D -C "$5/a/libkunlunk200.so" | grep -F 'kunlun::common_q4_queue56('
