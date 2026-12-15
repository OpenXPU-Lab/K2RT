#!/usr/bin/env sh
# SPDX-License-Identifier: Apache-2.0
set -eu
[ "$#" = 5 ] || { echo 'usage: sh stage44.sh K2RT_ROOT NEW_STAGE QUANT_RAW ONCHIP_RAW FOLD_RAW' >&2; exit 2; }
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
mkdir "$2"
mkdir "$2/assets"
sh "$1/examples/main43/native/stage_sources.sh" "$2"
cp "$here"/native/* "$2/"
python3 -IB "$here/verify.py" images "$3" "$4" "$5" --stage "$2/assets"
