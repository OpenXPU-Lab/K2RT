#!/usr/bin/env sh
# SPDX-License-Identifier: Apache-2.0
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
shared="$here/../../main41/native/src"
for name in abi41.h pack.cpp pack.h adapter.cpp iq2s.cpp halfbound.cpp halfbound.h \
    iq3xxs.cpp iq3xxs.h id18r.cpp id18r.h k2rt41_iq2s.h; do
    cp "$shared/$name" "$1/$name"
done
for source in "$here"/src/*; do
    cp "$source" "$1/"
done
