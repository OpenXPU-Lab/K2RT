#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Mount the K2RT checkout at /src, this folder at /candidate, the toolchain
# package at /pkg/sdk.tgz and an empty writable output directory at /out.
set -euo pipefail
cd /src
source tools/kl1/build_kernel.sh
for side in a b; do
    (
        mkdir "/out/$side"
        init_kl1 /pkg/sdk.tgz
        trap 'rm -r -- "$build_root"' EXIT
        build_kl1 k2rt46_w8_q5_encode_m1 /candidate/encode.xpu "/out/$side/w5enc" -I/src
        build_kl1 k2rt46_w8_q5_partial_m1 /candidate/partial.xpu "/out/$side/w5mac" -I/src
        build_kl1 k2rt46_w8_q5_fold_m1 /candidate/fold.xpu "/out/$side/w5fold" -I/src
    )
done
for stem in w5enc w5mac w5fold; do
    for ext in elf bin ll; do cmp "/out/a/$stem.$ext" "/out/b/$stem.$ext"; done
    cmp "/out/a/$stem.asm" <(sed "s@^/out/b/$stem.elf:@/out/a/$stem.elf:@" "/out/b/$stem.asm")
done
python3 -IB - <<'PY'
from pathlib import Path
import hashlib, csv
def sha(x):return hashlib.sha256(x).hexdigest()
out=Path('/out/admitted')
out.mkdir()
pin='7946fc861bd0eb5b1299096efb8cc846a7f346064a63f3542668f6fc97c2812d'
path=Path('/candidate/images.csv')
if sha(path.read_bytes())!=pin:raise ValueError('manifest drift')
for row in csv.DictReader(path.read_text().splitlines()):
    role=row['role']
    if role == 'd46ba':
        print('Reuse',role,'from the existing provider. Verify separately against images.csv.')
        continue
    prefix=Path('/out/a')/role
    data=prefix.with_suffix('.bin').read_bytes()
    elf=prefix.with_suffix('.elf').read_bytes()
    loader=data.ljust(int(row['loader_bytes']),b'\0')
    if len(data)!=int(row['raw_bytes']) or sha(data)!=row['raw_sha256'] or sha(elf)!=row['elf_sha256'] or sha(loader)!=row['loader_sha256']:
        raise ValueError((role,'kernel identity drift',sha(data),sha(elf),sha(loader)))
    (out/(role+'.bin')).write_bytes(loader)
    (out/(role+'.elf')).write_bytes(elf)
    print(role,len(loader),sha(loader))
PY
