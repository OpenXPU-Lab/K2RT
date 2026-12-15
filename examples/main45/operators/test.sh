#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
(cd "$here/dense" && sha256sum --quiet -c SHA256SUMS)
(cd "$here/gdn" && sha256sum --quiet -c SHA256SUMS)
for family in dense gdn moe; do
    bash "$here/$family/test.sh" "$root"
done
python3 -IB "$root/examples/main41/native/provider17/stage.py" "$root" "$tmp/provider"
bash "$here/iq4/native/test.sh" "$here/dense" "$tmp/provider/backends/kl1/v04" "$tmp/provider/include" "$tmp/iq4"
python3 -IB "$here/check.py"
