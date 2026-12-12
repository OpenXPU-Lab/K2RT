#!/usr/bin/env sh
set -eu
unset K2RT_V04_MIXED_ENGINES

if [ "$#" -ne 2 ]; then
    echo 'usage: sh host-check.sh XRE_INCLUDE ARCHIVED_RUST_LIBK2RT_SO' >&2
    exit 2
fi
code=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
include=$(realpath "$1")
rust=$(realpath "$2")
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
cc -std=c11 -Wall -Wextra -Werror -O2 -fPIC -shared -I"$include" \
    "$code/host_xre.c" -Wl,-soname,libxpurt.so.1 -o "$tmp/libxpurt-test.so"
sh "$code/build.sh" "$include" "$tmp/libxpurt-test.so" "$rust" "$tmp/provider" >/dev/null
python3 -B "$code/host_check.py" "$tmp/provider"
for fault in '' launch wait copy upload download; do
    PYTHONPATH="$code/../../.." python3 -B "$code/host_graph.py" "$tmp/provider" $fault
done
for cycle_case in ready reject upload upload-wait launch wait download; do
    PYTHONPATH="$code/../../.." python3 -B "$code/host_cycle.py" "$tmp/provider" "$cycle_case"
done
for aux_case in ready both reject main-wait aux-wait aux-launch create-uncertain alias destroy; do
    PYTHONPATH="$code/../../.." python3 -B "$code/host_aux.py" "$tmp/provider" "$aux_case"
done

cc -std=c11 -Wall -Wextra -Werror -O2 -fPIC -shared -DK2RT_TEST_SDNN -I"$include" \
    "$code/host_xre.c" -Wl,-soname,libxpurt.so.1 -o "$tmp/libxpurt-sd-test.so"
K2RT_ENABLE_SDNN_BIND=1 sh "$code/build.sh" "$include" "$tmp/libxpurt-sd-test.so" "$rust" "$tmp/provider-sd" >/dev/null
for mode in disabled enabled; do
    PYTHONPATH="$code/../../.." python3 -B "$code/host_sdnn.py" "$tmp/provider-sd/libk2rt-v04-native.so" "$mode"
done
for mode in disabled enabled launch-fault registry-alias; do
    PYTHONPATH="$code/../../.." python3 -B "$code/host_mixed.py" "$tmp/provider-sd/libk2rt-v04-native.so" "$mode"
done
PYTHONPATH="$code/../../.." python3 -B "$code/host_mixed.py" "$tmp/provider/libk2rt-v04-native.so" no-sd-build

mkdir "$tmp/parameters"
cc -std=c11 -Wall -Wextra -Werror -O2 -I"$include" \
    "-DKL1_PARAMETER_ROOT=\"$tmp/parameters/\"" "$code/../../../runtime/transport/v04/peer_case.c" \
    -L"$tmp/provider" -l:libxpurt.so.1 '-Wl,-rpath,$ORIGIN/provider' -o "$tmp/peer-case"
python3 -B "$code/../../../runtime/transport/v04/host_peer.py" "$tmp"
