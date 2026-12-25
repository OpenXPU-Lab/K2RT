#!/usr/bin/env bash
# The assembler emits text to stdout. No executable images are built.
set -euo pipefail
cd /src
archive=$(realpath "$1")
source /src/tools/kl1/build_kernel.sh
init_kl1 "$archive"
trap 'rm -r -- "$build_root"' EXIT
sha256sum "$xtdk/bin/llvm-mc"
echo "34c708d7e9439f7371efc1198bbce93ad23bb5adc824911015b11f4e6355889c  $xtdk/bin/llvm-mc" | sha256sum -c -
for config in xpu xpu1-feature xpu2-feature xpu2; do
    args=(--triple=xpu)
    case "$config" in
        xpu1-feature) args+=(-mattr=+xpu1) ;;
        xpu2-feature) args+=(-mattr=+xpu2) ;;
        xpu2) args=(--triple=xpu2) ;;
    esac
    for opcode in fix2float fix2float_u.rz; do
        printf '=== assembler %s %s ===\n' "$config" "$opcode"
        status=0
        printf '%s r5, r6\n' "$opcode" | xt_build_tool llvm-mc "${args[@]}" --show-encoding 2>&1 || status=$?
        printf 'rc=%s\n' "$status"
    done
    printf '=== archived bytes %s ===\n' "$config"
    status=0
    printf '0xab 0x22 0x03 0x0a\n' | xt_build_tool llvm-mc "${args[@]}" --disassemble 2>&1 || status=$?
    printf 'rc=%s\n' "$status"
done
