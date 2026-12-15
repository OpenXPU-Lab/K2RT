#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# = 10 ]] || { echo 'usage: serve.sh ENGINE STRATA PROFILE WEIGHTS_RECEIPT MODEL PLE PROVIDER17_ROOT XRE_LIB_DIR WINDOW NEW_RUN' >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
provider=$(realpath "$7")
model=$(realpath "$5")
config="$provider/assets45/model.path"
test -f "$provider/lib/libk2rt45-full.so"
test "$(head -n 1 "$config")" = "$model"
exec python3 -IB "$here/../main42/strata/local41.py" \
    --engine "$1" --upstream "$2" --profile "$3" --weights-receipt "$4" \
    --model "$model" --ple "$6" --provider "$provider/lib/libk2rt45-full.so" \
    --provider-config "$config" --native-lib-dir "$provider/lib" --native-lib-dir "$8" \
    --controller-window "$9" --run "${10}" --suite serve --engine-port 23062 --api-port 23063 \
    --arm hybrid --rowwise --layers 7,15,16,19,20,21,23,24,25,27,29,30,31,32,36,38,39 \
    --threads 4 --context 4096 --startup-timeout 360
