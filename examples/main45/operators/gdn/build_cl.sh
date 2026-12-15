#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# = 2 ]] || { echo 'usage: build_cl.sh KL1_SDK_TGZ NEW_OUTPUT' >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
sdk=$(realpath "$1")
mkdir -- "$2"
out=$(realpath "$2")
(
    cd "$here/cl"
    sha256sum -c <<'PINS'
9c06b08c6b63ae20a7a37543e79a80d3af0b0080d602a3f3ebc466d672be2ade  conv_step.xpu
150fbc563140c39c8759658de8943524db6ff89715a36dbfec0a0042a0f4dd87  gdn_step.xpu
a899493d0cc14b04b38a2f41eb0f55f28b56b6d107003512006bedfa028c864d  tensor/kl1_rows12/common.h
PINS
)
source "$here/cl/tools/kl1/build_kernel.sh"
for side in a b; do
    (
        mkdir "$out/$side"
        init_kl1 "$sdk"
        trap 'rm -rf -- "$build_root"' EXIT
        build_kl1 k2rt42_gdn_conv_m1 "$here/cl/conv_step.xpu" "$out/$side/conv" -I"$here/cl"
        build_kl1 k2rt41_gdn_recurrent_m1 "$here/cl/gdn_step.xpu" "$out/$side/recurrent" -I"$here/cl"
    )
done
for role in conv recurrent; do
    for suffix in elf bin ll; do cmp "$out/a/$role.$suffix" "$out/b/$role.$suffix"; done
done
python3 -IB - "$out" "$here/owner.h" <<'PY'
from hashlib import sha256
from pathlib import Path
import re
import sys

out = Path(sys.argv[1])
header = Path(sys.argv[2]).read_text()
results = []
for name, label, size, raw_sha in (
    ("conv", "CONV", 8572, "07990d28b2011233b1d626f7f93b431ef2d646cf0e230a185cf71858a5786a27"),
    ("recurrent", "RECUR", 7052, "85a67c60f49760a909846ad7a46ac676ae780d91a5578ce68418d95c7a99e4a9"),
):
    raw = (out / "a" / f"{name}.bin").read_bytes()
    elf = (out / "a" / f"{name}.elf").read_bytes()
    image = raw.ljust((len(raw) + 63) // 64 * 64, b"\0")
    for tag, data in (("ELF", elf), ("IMAGE", image)):
        pin = re.search(rf'^#define K2RT45_GDN_{label}_{tag} "([0-9a-f]{{64}})"$', header, re.M)[1]
        if sha256(data).hexdigest() != pin:
            raise ValueError(f"{name}: {tag} identity differs from the admitted image")
    if len(raw) != size or sha256(raw).hexdigest() != raw_sha:
        raise ValueError(f"{name}: raw length or identity mismatch")
    results.append((name, image))
for name, image in results:
    with (out / f"{name}.loader.bin").open("xb") as stream:
        stream.write(image)
    print(f"{name}: verified ELF, raw image, and {len(image)}-byte loader")
PY
