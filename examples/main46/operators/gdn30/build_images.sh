#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 4 ]] || { echo 'usage: build_images.sh K2RT_ROOT KL1_SDK_TGZ PINNED_HEAD_LOADERS NEW_OUTPUT' >&2; exit 2; }
root=$(realpath "$1")
sdk=$(realpath "$2")
head=$(realpath "$3")
here=$(cd "$(dirname "$0")" && pwd)
mkdir -- "$4"
out=$(realpath "$4")
iq="$root/examples/main46/operators/iq4/kernels"
w5="$root/examples/main46/operators/w5"
gdn="$root/examples/main46/operators/gdn46"
cl="$root/examples/main45/operators/gdn/cl"
dense="$root/examples/main45/operators/dense"
source "$root/tools/kl1/build_kernel.sh"
cd "$root"
for side in a b; do
    (
        mkdir "$out/$side"
        init_kl1 "$sdk"
        trap 'rm -r -- "$build_root"' EXIT
        emit() {
            local role=$1 symbol=$2 file=$3
            shift 3
            build_kl1 "$symbol" "$file" "$out/$side/$role" "$@"
        }
        emit activation k2rt45_iq4_activation "$iq/activation.xpu" -I"$iq"
        emit conv k2rt42_gdn_conv_m1 "$cl/conv_step.xpu" -I"$cl"
        emit d46ba k2rt46_bf16_beta_alpha_m1 "$here/beta.xpu" -I"$here"
        emit d46enc k2rt46_encode_f32_q8k_w13_ew_m1 "$gdn/encode.xpu" -I"$here"
        emit d46ew k2rt44_q4k_affine_ew_w13_m1 "$dense/w13ew/affine.xpu" -I"$dense" -DINPUT_P=0
        emit encode k2rt46_encode_f32_w13_k4096 "$here/out_encode.xpu" -I"$here"
        emit f32 k2rt46_f32_q8k_tiny_pad320 "$here/f32_tiny.xpu" -I"$here"
        emit fold k2rt45_iq4_fold "$iq/fold.xpu" -I"$iq" -ffp-contract=off
        emit ordered k2rt46_w13ew_out_m1 "$here/out_ordered.xpu" -DINPUT_P=0 -DW13_K=4096 -DW13_N=2048 -I"$here"
        emit packet k2rt46_gdn_packet_m1 "$here/mid.xpu" -DGDN_POST=0 -I"$here"
        emit post k2rt46_gdn_post_m1 "$here/mid.xpu" -DGDN_POST=1 -I"$here"
        emit probe k2rt45_iq4_probe "$iq/probe.xpu" -I"$iq" -DRAW_PARTIAL=1
        emit recurrent k2rt41_gdn_recurrent_m1 "$cl/gdn_step.xpu" -I"$cl"
        emit w5enc k2rt46_w8_q5_encode_m1 "$w5/encode.xpu" -I"$here"
        emit w5fold k2rt46b_w8_q5_simd_m1 "$here/w5_fold_simd.xpu" -I"$here"
        emit w5mac k2rt46_w8_q5_partial_m1 "$w5/partial.xpu" -I"$here"
    )
done
python3 -IB "$here/loaders.py" "$out" "$head"
