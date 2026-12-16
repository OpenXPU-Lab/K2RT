#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# = 3 ]] || { echo 'usage: rebuild.sh COMMUNITY_CHECKOUT XTDK_TGZ NEW_OUTPUT' >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "$1")
kit=$(realpath "$2")
test "$(git -C "$repo" rev-parse HEAD)" = 6c71021078922324176dfb38540399474d442a65
printf '%s  %s\n' 494086d47f284e7756a0f2303a1d1cd79df11455081eb7448fe485e2b90b7e3c "$kit" | sha256sum -c -
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
mkdir "$scratch/git" "$scratch/sdk" "$3"
out=$(realpath "$3")
git -C "$repo" archive HEAD | tar -xf - -C "$scratch/git"
for name in kunlun-attention-matmul.xpu kunlun-attention-softmax-fast.xpu attention-config.h fp16-device.h; do
    cmp "$here/kernels/$name" "$scratch/git/kernels/$name"
done
tar -xzf "$kit" -C "$scratch/sdk"
export XTDK_DIR="$scratch/sdk/xtdk-llvm15-ubuntu1604_x86_64"
unset LD_LIBRARY_PATH
for name in kunlun-attention-matmul kunlun-attention-softmax-fast; do
    bash "$scratch/git/cmake/compile-native.sh" "$scratch/git/kernels/$name.xpu" "$out"
done
python3 -IB - "$here" "$out" <<'PYVERIFY'
from hashlib import sha256
import json
from pathlib import Path
import sys

root,out=map(Path,sys.argv[1:])
pins=json.loads((root/"images.json").read_bytes())
for role,stem in (("matmul","kunlun-attention-matmul"),("softmax","kunlun-attention-softmax-fast")):
    expected=pins[role]
    elf=(out/f"{stem}.linked.elf").read_bytes()
    raw=(out/f"{stem}.bin").read_bytes()
    entry=(out/f"{stem}.entry").read_text().strip()
    loader=raw.ljust(expected["loader_bytes"],b"\0")
    for data,key in ((elf,"elf_sha256"),(raw,"raw_sha256"),(loader,"loader_sha256")):
        if sha256(data).hexdigest()!=expected[key]:
            raise SystemExit(f"{role}: {key} differs from the frozen image")
    if len(raw)!=expected["raw_bytes"] or entry!=expected["symbol"]:
        raise SystemExit(f"{role}: size or entry differs from the frozen image")
    (out/f"{role}.loader.bin").write_bytes(loader)
    print(f"{role}: original entry, ELF, raw image and loader verified")
PYVERIFY
