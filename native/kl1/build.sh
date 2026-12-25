#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# = 2 || $# = 3 ]] || { echo 'usage: build.sh K2RT_ROOT NEW_OUTPUT [MAIN46_EXAMPLES_PARENT]' >&2; exit 2; }
repo=$(realpath "$1")
here=$(cd "$(dirname "$0")" && pwd)
[[ "$here" -ef "$repo/native/kl1" ]] || { echo 'K2RT_ROOT and script disagree' >&2; exit 2; }
pack="$here/packers"
(cd "$here" && sha256sum --check --strict packers/SHA256SUMS)
# Optional historical preview inputs must identify the same accepted source.
if [[ $# = 3 ]]; then
    preview=$(realpath "$3")
    for file in iq4/pack.{h,cpp} w5/pack.{h,cpp} q5_lane8/pack.h w13_radix4/{pack,normal}.{h,cpp}; do
        input="$preview/main46/operators/$file"
        if ! cmp -s "$pack/$file" "$input"; then
            # Current source archives carry an include at this historical path.
            printf '// SPDX-License-Identifier: Apache-2.0\n#include "../../../../native/kl1/packers/%s"\n' "$file" |
                cmp - "$input"
            cmp "$pack/$file" "$preview/../native/kl1/packers/$file"
        fi
    done
fi
mkdir -- "$2"
out=$(realpath "$2")
cxx=${CXX:-g++}
sources=(
    "$here/native_weight.cpp"
    "$here/iq/host/wsd43.cpp"
    "$pack/out46/pack.cpp"
    "$pack/w13ew/pack.cpp"
    "$pack/w13/affine.cpp"
    "$pack/w8k32/pack.cpp"
    "$pack/iq4/pack.cpp"
    "$pack/w5/pack.cpp"
    "$pack/w13_radix4/pack.cpp"
    "$pack/w13_radix4/normal.cpp"
)
flags=(-std=c++17 -Wall -Wextra -Werror -iquote "$pack/include")
for opt in 0 3; do
    "$cxx" "${flags[@]}" "-O$opt" -fsanitize=undefined -fno-sanitize-recover=all \
        "${sources[@]}" "$here/test_weight.cpp" -o "$out/test-weight-o$opt"
    "$out/test-weight-o$opt"
    "$cxx" "${flags[@]}" "-O$opt" -fsanitize=undefined -fno-sanitize-recover=all \
        "${sources[@]}" "$here/test_weight_q5.cpp" -o "$out/test-weight-q5-o$opt"
    "$out/test-weight-q5-o$opt"
done
objects=()
for src in "${sources[@]}"; do
    object="$out/${#objects[@]}.o"
    "$cxx" "${flags[@]}" -O3 -fPIC -c "$src" -o "$object"
    objects+=("$object")
done
ar rcsD "$out/libk2rt-native-weight.a" "${objects[@]}"

