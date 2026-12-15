#!/usr/bin/env sh
# SPDX-License-Identifier: Apache-2.0
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
repo=$(realpath "$here/../../..")
shared="$repo/examples/main41/native"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
case "$#" in
    0) python3 -IB "$shared/provider17/stage.py" "$repo" "$tmp/provider"
       headers="$tmp/provider" ;;
    1) headers=$(realpath "$1") ;;
    *) exit 2 ;;
esac
python3 -IB "$here/plan43.py" --out "$tmp/plans"
(cd "$tmp/plans" && sha256sum -c "$here/tests/plans.sha256")
mkdir "$tmp/src"
sh "$here/stage_sources.sh" "$tmp/src"
for profile in slim full; do
    "${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror -fsyntax-only \
        -I"$tmp/plans/$profile" -I"$headers/backends/kl1/v04" -I"$headers/include" -I"$repo/include" \
        "$tmp/src/resident.cpp" "$tmp/src/adapter.cpp" "$tmp/src/wsd43.cpp"
done
for opt in 0 3; do
    "${CXX:-c++}" "-O$opt" -std=c++17 -Wall -Wextra -Werror -fsanitize=undefined \
        -I"$headers/backends/kl1/v04" -I"$headers/include" -I"$repo/include" \
        "$here/tests/resident_smoke.cpp" -o "$tmp/dispatch"
    "$tmp/dispatch"
done

(cd "$tmp" && python3 -IB "$here/tests/reference.py")
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all \
    -I"$here/src" "$here/src/wsd43.cpp" "$here/tests/pack_test.cpp" -o "$tmp/pack"
(cd "$tmp" && ./pack)
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all \
    -I"$here/src" "$here/src/prefill.cpp" "$here/tests/prefill.cpp" -o "$tmp/prefill"
"$tmp/prefill"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all \
    -I"$here/src" "$here/tests/gather.cpp" -o "$tmp/gather"
"$tmp/gather"
