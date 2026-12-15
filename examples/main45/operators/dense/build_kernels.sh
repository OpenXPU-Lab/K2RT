#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# = 3 ]] || { echo 'usage: build_kernels.sh CANDIDATE KL1_SDK_TGZ NEW_OUTPUT' >&2; exit 2; }
candidate=$1
sdk=$(realpath "$2")
here=$(cd "$(dirname "$0")" && pwd)
case "$candidate" in
    w13ew|w13q5|w8stream|out46) ;;
    *) exit 2 ;;
esac
mkdir -- "$3"
out=$(realpath "$3")
src="$here/$candidate"
source "$here/tools/kl1/build_kernel.sh"
roles=()
emit() {
    local role=$1 symbol=$2 file=$3
    shift 3
    roles+=("$role")
    build_kl1 "$symbol" "$src/$file" "$out/$side/$role" -I"$here" "$@"
}
for side in a b; do
    (
        mkdir "$out/$side"
        init_kl1 "$sdk"
        trap 'rm -rf -- "$build_root"' EXIT
        case "$candidate" in
            w13ew)
                emit encode k2rt44_q4k_ew_encode_m1 encode.xpu
                emit ordered k2rt44_q4k_affine_ew_w13_m1 affine.xpu -DINPUT_P=0 ;;
            w13q5)
                emit encode k2rt44_encode_q8k_w13_k4 qkvz/encode.xpu
                emit fold k2rt44_q5k_fold_n12288_m1 qkvz/fold.xpu -DQ5_FOLD_COLUMNS=12288
                emit encodeout k2rt45_encode_q8k_w13_k4_k4096 out/encode.xpu
                emit foldout k2rt45_q5k_fold_k4096_n2048_m1 out/fold.xpu ;;
            w8stream)
                emit encode k2rt44_encode_q8_0_expanded encode.xpu
                emit ordered k2rt44_q8_0_w8_stream_m1 stream.xpu ;;
            out46)
                emit encode k2rt45_encode_q8k_w13_q4_k4096 encode.xpu
                emit fold k2rt45_q4k_fold_k4096_n2048_m1 fold.xpu ;;
        esac
        printf '%s\n' "${roles[@]}" > "$out/$side/roles"
    )
done
cmp "$out/a/roles" "$out/b/roles"
while IFS= read -r role; do
    for suffix in elf bin ll; do cmp "$out/a/$role.$suffix" "$out/b/$role.$suffix"; done
done < "$out/a/roles"
python3 -IB "$here/verify_images.py" build "$candidate" "$out"
