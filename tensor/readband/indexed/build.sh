#!/usr/bin/env bash
set -euo pipefail
source /src/tools/kl1/build_kernel.sh
init_kl1 /pkg
op=0
for family in gather scatter transpose; do
    bulk=0
    for mode in line bulk; do
        entry=${family}_${mode}
        build_kl1 "$entry" /src/tensor/readband/indexed/tile.xpu "/out/$entry" -DOP="$op" -DBULK="$bulk"
        bulk=1
    done
    op=$((op+1))
done
