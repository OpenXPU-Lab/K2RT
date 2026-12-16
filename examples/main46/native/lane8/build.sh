#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 11 ]] || { echo 'usage: build.sh MODE ROOT SO M4 BASE NORMAL_MODE PACKED WIDE LANE_BUILD LANE_WEIGHTS NEW_OUT' >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
out=${11}
mkdir -- "$out"
out=$(realpath "$out")
python3 -B "$here/prepare.py" "$1" "$6" "$out/mode" --lane-images "$9" --weights "${10}"
test -s "$out/mode/READY"
test ! -e "$out/mode/HOST_ONLY"
bash "$out/mode/native/build_joint.sh" "$2" "$3" "$4" "$5" "$out/mode/images" "$7" "$8" "$out/joint"
