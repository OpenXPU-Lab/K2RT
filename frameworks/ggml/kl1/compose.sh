#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Render a new tree without changing a checkout. No devices, SDK or network.
set -euo pipefail
[[ $# == 2 || ( $# == 3 && ${3:-} == --managed ) ]] || { echo 'usage: compose.sh LLAMA_GIT_OR_PINNED_TAR NEW_DIRECTORY [--managed]' >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
up=$(realpath -e "$1")
out=$(realpath -m "$2")
mkdir -m 700 -- "$out"
cd "$out"
export PYTHONDONTWRITEBYTECODE=1
rev=f68cd9fffdbb8fa995ef0b912da33eeaafba004e
if [[ -d $up ]]; then
    test "$(git -C "$up" rev-parse --verify "$rev^{commit}")" = "$rev"
    git -C "$up" archive --format=tar --prefix=llama/ "$rev" | tar --no-same-owner -xf -
else
    echo "26c33c244c5ac633b97767c1f3bd08321f8e64fe3f6bf92bfe9912432635fc3f  $up" | sha256sum -c --strict -
    tar --no-same-owner -xf "$up"
fi
dense="$root/runtime/dense_q4"
group="$dense/group56"
queue="$here/queue"
(
    cd "$group"
    sha256sum --strict --quiet -c SHA256SUMS
    sha256sum --strict --quiet -c ROOTS56.SHA256SUMS
)
g=llama/ggml/src/ggml-kunlun
src=kit/runtime/dense_q4
mkdir -p "$src" generated
ln -s "$root/include" kit/include
sed -i 's/\r$//' "$g/ggml-kunlun.cpp" "$g/CMakeLists.txt" llama/src/llama-context.{cpp,h} llama/src/llama-model.cpp
git -C llama apply "$queue/integration.patch"
git -C llama apply "$here/project/integration.patch"
cp "$queue/single-rms-mul.inc" "$here/project"/k2rt-*.inc "$g/"
cp "$here/scratch/k2rt-scratch.inc" "$g/"
git -C llama apply "$here/scratch/scratch.patch"
cp "$here/model/front/k2rt-model-weight.inc" "$g/"
git -C llama apply "$here/model/front/model.patch"
cp "$dense"/{k2rt_dense_q4.h,dense_q4.cpp,exports.map,model-weight.inc,k2rt_model_q4.h} "$src/"
(
    cd generated
    cp "$group/public/ffn56.hpp" "$group/gqa/public/qkv56.hpp" "$group/v11/public/chain56.hpp" .
    cp "$group/capture/public/adapt.py" "$group/duo/public/groups.py" .
    python3 -B groups.py
)
python3 -IB "$group/roots56/public/overlay.py" "$g" "$src" generated
sha256sum -c --strict "$here/rendered.sha256"
if [[ ${3:-} == --managed ]]; then
    mkdir "$src/provider"
    cp "$dense/provider/managed.hpp" "$src/provider/"
    git -C llama apply "$here/model/managed.patch"
    sha256sum -c --strict "$here/model/managed.sha256"
fi
