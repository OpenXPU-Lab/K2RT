#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 4 ]] || { echo 'usage: test.sh PUBLIC_K2RT_TREE COMBINED_XRE_HEADERS CANDIDATE_SO BASELINE_SO' >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
src=$(realpath "$1")
headers=$(realpath "$2")
candidate=$(realpath "$3")
baseline=$(realpath "$4")
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
mkdir -p "$tmp/src/runtime"
cp -R "$src/compiler" "$tmp/src/"
python3 -IB - "$src/runtime/native.py" "$tmp/src/runtime/native.py" <<'PY_NATIVE17'
from pathlib import Path
import sys
original,out=map(Path,sys.argv[1:])
text=original.read_text()
for old,new,count in (("U8 * 16","U8 * 17",2),("Arg * 16","Arg * 17",1)):
    if text.count(old)!=count: raise ValueError("public Native caller shape")
    text=text.replace(old,new)
out.write_text(text)
PY_NATIVE17
cp "$here/check_capacity.py" "$tmp/"
cc -std=c11 -Wall -Wextra -Werror -O2 -fPIC -shared -DK2RT_TEST_SDNN -I"$headers"    "$here/mock_xre.c" -Wl,-soname,libxpurt.so.1 -o "$tmp/libxpurt.so.1"
export K2RT_V04_ENABLE_SDNN=1 K2RT_V04_RESIDENT_IMAGES=1 K2RT_V04_MIXED_ENGINES=1
LD_LIBRARY_PATH="$tmp" python3 -IB "$tmp/check_capacity.py" "$candidate" 64
LD_LIBRARY_PATH="$tmp" python3 -IB "$tmp/check_capacity.py" "$baseline" 32
cmp <(nm -D --defined-only "$candidate" | awk '{print $2,$3}')     <(nm -D --defined-only "$baseline" | awk '{print $2,$3}')
