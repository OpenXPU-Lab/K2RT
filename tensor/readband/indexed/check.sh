#!/bin/sh
set -eu
out=$1
mkdir -p "$out"
src=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
op=0
for family in gather scatter transpose; do
  bulk=0
  for mode in line bulk; do
    entry=${family}_${mode}
    c++ -std=c++17 -Wall -Wextra -Werror -O2 -x c++ -include "$src/host.hpp" \
      -DOP="$op" -DBULK="$bulk" -DENTRY="$entry" -c "$src/tile.xpu" -o "$out/$entry.o"
    bulk=1
  done
  op=$((op+1))
done
c++ -std=c++17 -O2 -Wall -Wextra -Werror "$src/check.cpp" "$out"/*.o -o "$out/indexed-host"
"$out/indexed-host"
