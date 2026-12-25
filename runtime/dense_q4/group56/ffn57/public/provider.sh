#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# BASE contains the unmodified GROUP56 and QUEUE56 public source trees.
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
base=$(realpath -e "$1")
shift
t=$(mktemp -d)
cp -r "$base"/{queue56,duo,capture} "$t/"
src="$t/queue56/public"
cp "$d/lifetime.py" "$src/"
printf '\nimport runpy,sys\nsys.argv=[str(d/"lifetime.py"),str(d)]\nrunpy.run_path(sys.argv[0],run_name="__main__")\n' >> "$src/add.py"
sed -i 's/spec.inc,queue56.inc,add.py/spec.inc,queue56.inc,add.py,lifetime.py/' "$src/build.sh"
bash "$src/build.sh" "$@"
nm -D -C "$5/a/libkunlunk200.so" | grep -F 'kunlun::common_q4_queue57('
