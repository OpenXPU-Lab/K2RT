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
        build_kl1 k2rt46b_w8_q5_simd_m1 /candidate/fold.xpu "/out/$side/w5simd46b" -I/src
    )
done
for stem in w5simd46b; do
    for ext in elf bin ll; do cmp "/out/a/$stem.$ext" "/out/b/$stem.$ext"; done
    cmp "/out/a/$stem.asm" <(sed "s@^/out/b/$stem.elf:@/out/a/$stem.elf:@" "/out/b/$stem.asm")
done
python3 -IB /candidate/check_asm.py /out/{a,b}/w5simd46b.asm
python3 -IB - <<'PY'
from pathlib import Path
import hashlib, csv
def sha(x):return hashlib.sha256(x).hexdigest()
out=Path('/out/admitted')
out.mkdir()
pin='fab144ff81ce3699bed71d45dc0477f01a148e4079e4dd58f82398e78f7a512c'
path=Path('/candidate/images.csv')
if sha(path.read_bytes())!=pin:raise ValueError('manifest drift')
for row in csv.DictReader(path.read_text().splitlines()):
    role=row['role']
    if role != 'w5simd46b':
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
