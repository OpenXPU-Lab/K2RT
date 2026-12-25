#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
base=$(realpath -e "$1")
root=$(realpath -e "$2")
kl=$(realpath -e "$3")
layer=$(realpath -e "$4")
rust=$(realpath -e "$5")
out=$(realpath -e "$6")
export LD_LIBRARY_PATH="$rust:$kl/lib:$XDNN/so:$XRE/lib64"
for op in mock ffn qkv;do
    cd "$(mktemp -d)"
    cp "$base"/public/{ffn56.hpp,bench.cpp,mock.cpp,build.sh} .
    cp "$base"/gqa/public/qkv56.hpp .
    cp "$base"/v11/public/{chain56.hpp,test.sh,test.cpp,abi.cpp} .
    cp "$base"/capture/public/{mock.py,adapt.py,mock-state.inc,first56.inc} .
    cp "$d"/{groups.py,duo56.inc,mock-duo.py,launch-test.inc} .
    sha256sum -c - <<'SHA'
da9c28670361a03969e88765910007157a89118ef645a6e6aabaedee90b539f9  bench.cpp
647c753222ddd9170da38c4419a8a147db6fa6c0aa6648fec9d86e123fa6ef25  mock.cpp
SHA
    if [ "$op" = mock ];then
        python3 -B groups.py
        mkdir "$out/include"
        cp {ffn56,qkv56,chain56}.hpp "$out/include/"
        python3 -B mock.py
        python3 -B mock-duo.py
        bash test.sh . . "$root" "$kl" "$layer" "$rust"
    else
        if [ "$op" = qkv ];then
            git apply --check "$base/gqa/public/qkv56.patch"
            git apply "$base/gqa/public/qkv56.patch"
        fi
        python3 -B groups.py "$op"
        for file in {ffn56,qkv56,chain56}.hpp;do cmp "$file" "$out/include/$file"; done
        mkdir "$out/$op"
        cp bench.cpp "$out/$op/"
        bash build.sh "$root" "$kl" "$rust" "$out/$op"
    fi
done
