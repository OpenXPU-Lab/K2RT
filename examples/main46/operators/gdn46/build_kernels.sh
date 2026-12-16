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
        build_kl1 k2rt46_encode_f32_q8k_w13_ew_m1 /candidate/encode.xpu "/out/$side/d46enc" -I/src
        build_kl1 k2rt46_bf16_beta_alpha_m1 /candidate/beta.xpu "/out/$side/d46ba" -I/src
    )
done
for stem in d46enc d46ba; do
    for ext in elf bin ll; do cmp "/out/a/$stem.$ext" "/out/b/$stem.$ext"; done
    cmp "/out/a/$stem.asm" <(sed "s@^/out/b/$stem.elf:@/out/a/$stem.elf:@" "/out/b/$stem.asm")
done
python3 -IB - <<'PY'
from pathlib import Path
import hashlib, csv
def sha(x):return hashlib.sha256(x).hexdigest()
out=Path('/out/admitted')
out.mkdir()
pin='b1d88b2ab66f41088b032d204f04a42210f396a80e6a7afe35b0b95b2d1855e9'
path=Path('/candidate/images.csv')
if sha(path.read_bytes())!=pin:raise ValueError('manifest drift')
for row in csv.DictReader(path.read_text().splitlines()):
    role=row['role']
    if role in ('d46ew','d46quant','d46out'):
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
