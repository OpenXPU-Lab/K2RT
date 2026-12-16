#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Inputs: K2RT, fresh K52 stage, public MOE53 graph, records.json, new output
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$1")
base=$(realpath "$2")
prev=$(realpath "$3")
records=$(realpath "$4")
mkdir -- "$5"
out=$(realpath "$5")
mkdir "$out/tests"
cp "$prev"/{test.sh,evidence.py,counter53.inc} "$here/stage54.py" "$out/"
cp "$here/../graph/routes54.h" "$prev/regroup53.h" "$out/tests/"
cp "$prev/stage.py" "$out/stage.py"
python3 -IB "$here/mock54.py" "$prev/tests/test_rows.cpp" "$out/tests/test_mock.cpp"
python3 -IB "$here/replay54.py" "$out/tests/test_mock.cpp" "$records" "$out/tests/test_rows54.cpp"
sed -i 's|tests/test_rows.cpp|tests/test_rows54.cpp|;s|"$base" "$out/rows"|"$base" "$out/prev"\npython3 -IB "$here/stage54.py" "$out/prev" "$out/rows"|' "$out/test.sh"
bash "$out/test.sh" "$root" "$base" "$out/build"
