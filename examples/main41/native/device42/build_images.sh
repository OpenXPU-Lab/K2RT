#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Use the existing KL1 compiler container with the public repository at /src.
set -euo pipefail
test "$#" -eq 2
package=$(realpath "$1")
mkdir "$2"
out=$(realpath "$2")
repo=/src
device=$repo/examples/main41/native/device42
source "$repo/tools/kl1/build_kernel.sh"

# Stage the original relative source names while reusing the repository header.
source_root=$(mktemp -d)
trap 'rm -rf "$source_root" "${build_root:-}"' EXIT
cp -R "$device/tensor" "$source_root/tensor"
ln -s "$repo/tensor/kl1_rows12" "$source_root/tensor/kl1_rows12"
init_kl1 "$package"

raw_dir="$source_root/tensor/kl1_hpc_iq3s_raw"
cp "$raw_dir/encode17p_raw_iq3s.xpu" "$raw_dir/raw_iq3s.xpu"
build_kl1 k2rt_hpc_iq2s_encode17 "$raw_dir/raw_iq3s.xpu" "$out/q8_encode"
cp "$raw_dir/decode16_raw_iq3s.xpu" "$raw_dir/raw_iq3s.xpu"
build_kl1 k2rt_hpc_iq2s_decode16 "$raw_dir/raw_iq3s.xpu" "$out/iq2s_decode"
build_kl1 k2rt_hpc_iq2s_mac17 "$source_root/tensor/kl1_iq2s_mac17/product.xpu" "$out/sparse_mac"
build_kl1 k2rt_hpc_iq2s_fold20 "$source_root/tensor/kl1_hpc_iq2s_fold20/fold20.xpu" "$out/iq2s_fold20"
build_kl1 k2rt_hpc_iq2s_fold21 "$source_root/tensor/kl1_hpc_iq2s_fold21/fold21.xpu" "$out/iq2s_fold21"
build_kl1 k2rt_hpc_iq3xxs_decode21 "$source_root/tensor/kl1_iq3xxs_decode21/decode21.xpu" "$out/xxs_decode"
build_kl1 k2rt_hpc_iq3xxs_fold21 "$source_root/tensor/kl1_hpc_iq3xxs_fold21/fold21.xpu" "$out/xxs_fold"
