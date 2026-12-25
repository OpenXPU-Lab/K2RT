#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
export VISIBLE57=$(cd "$(dirname "$0")" && pwd)
base=$(realpath -e "$1")
shift
lib=$(realpath -e "$1")
fixed=$(realpath -e "$2")
out=$(realpath -e "$5")
t=$(mktemp -d)
cp -r "$base"/{queue56,duo,capture} "$t/"
cd "$t"
name=kunlun-kv-max-visible57
echo '5ab9458bef522a5b13a757af4cfc5f04522abcbc7841a38f7d31aca2c2d1f5f7  '"$lib/cmake/compile-native.sh" | sha256sum -c -
for arm in a b;do
    bash "$lib/cmake/compile-native.sh" "$VISIBLE57/$name.xpu" "$out/cl-$arm"
done
for ext in entry bin;do cmp "$out/cl-a/$name.$ext" "$out/cl-b/$name.$ext";done
cd "$out/cl-a"
test "$(( (($(stat -c %s "$name.bin")+255)/256+1)*256 ))" -le 16384
test -s "$name.bin" && test -s "$name.entry"
sha256sum "$name".{entry,bin}
cd "$t"
sed -i '/python3 -IB .*provider.py/a\    python3 -IB "$VISIBLE57/patch.py"' capture/public/build-lib.sh
grep -Fq 'VISIBLE57/patch.py' capture/public/build-lib.sh
bash queue56/public/build.sh "$@"
grep -aFq 'K2RT_KL1_KV57' "$out/a/libkunlunk200.so"
