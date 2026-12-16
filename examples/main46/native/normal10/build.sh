#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# The original joint build remains unchanged. Use this entry point explicitly.
set -euo pipefail
[[ $# == 10 ]] || { echo 'usage: build.sh ROOT SO M4 BASE B_IMAGES PACKED WIDE R4_BUILD SPARSE NEW_OUT' >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
out=${10}
mkdir -- "$out"
out=$(realpath "$out")
python3 -IB "$here/prepare.py" "$5" "$8" "$9" "$out/mode"
test -s "$out/mode/READY"
bash "$out/mode/native/build_joint.sh" "$1" "$2" "$3" "$4" "$out/mode/images" "$6" "$7" "$out/joint"
