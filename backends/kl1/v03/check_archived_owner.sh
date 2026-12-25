#!/usr/bin/env sh
set -eu

if [ "$#" -ne 3 ]; then
    echo "usage: sh check_archived_owner.sh XRE_TAR MEMBER_ROOT LIBRARY_MEMBER" >&2
    exit 2
fi
code=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT

case "/$2/$3/" in
    */../*|*/./*) exit 2 ;;
esac
case "$2:$3" in
    /*:*|*:/*) exit 2 ;;
esac
tar -xf "$1" -C "$tmp" -- "$2/include/xpu/defs.h" "$2/include/xpu/runtime.h" "$3"
sha256sum "$1" "$tmp/$2/include/xpu/defs.h" "$tmp/$2/include/xpu/runtime.h" "$tmp/$3"
cc -std=c11 -Wall -Wextra -Werror -O2 -fPIC -pthread \
    -I"$tmp/$2/include" -I"$code/../../../include" \
    -c "$code/archived_owner.c" -o "$tmp/archived_owner.o"
readelf -h "$tmp/archived_owner.o"
printf '\nProvider external symbol references\n'
nm -u "$tmp/archived_owner.o"
readelf -Ws "$tmp/$3" > "$tmp/xre-symbols"
nm -u "$tmp/archived_owner.o" | awk '{print $NF}' | sort > "$tmp/imports"
awk '/^xpu_/ {print}' "$tmp/imports" > "$tmp/xre-imports"
cat > "$tmp/expected" <<'EOF'
xpu_current_device
xpu_device_get_attr
xpu_free
xpu_malloc
xpu_memcpy
xpu_set_device
xpu_stream_destroy
xpu_wait
EOF
cmp "$tmp/expected" "$tmp/xre-imports"
while IFS= read -r symbol; do
    awk -v symbol="$symbol" '$4=="FUNC" && $7!="UND" && $8==symbol {print; found=1}
        END {if (!found) exit 1}' "$tmp/xre-symbols"
done < "$tmp/expected"
echo ARCHIVED_XRE_OWNER_COMPILE_PASS_NO_LINK_OR_SDK_CALLS
