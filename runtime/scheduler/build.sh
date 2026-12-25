#!/bin/bash
# Build audited fixed-PD processes, no device invocation. The mock never enters release/.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
vendor=$(realpath "$1")
profile=$(realpath "$2")
out=$(realpath "$3")
dataset=$(realpath "$4")
src=runtime/scheduler
rel="$out/release"
mock="$out/mock"
mkdir "$rel" "$mock"
echo "a90dbf3813d7d0625744235936314abff8a10c338c556f67bca23503d227eca5  $vendor/xtcl/include/xpu/runtime.h
9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0  $vendor/xre/libxpurt.so.1
d6c0b431bd7b8e7efb2733608880189571fef2bd4a078363a2c90a2cb604088b  $profile/qimages.h
3f94c9e37c45e8a34055af0f694e8a68f5e9b410424f14043087e271b9dda959  $profile/libkl1hal.a" | sha256sum -c -
rustc --edition=2021 -D warnings --cfg 'feature="dispatch"' --cfg 'feature="code_audit"' \
    -O --crate-type=cdylib --crate-name=k2rt runtime/lib.rs -o "$rel/libk2rt.so"
python3 -B "$src/pack.py" "$dataset" "$rel/cases.bin"
cp "$src/fleet.py" "$rel/"
cc=(gcc -std=c11 -Wall -Wextra -Werror -O2 -Iinclude -Ibackends/kl1 -I"$profile" -isystem "$vendor/xtcl/include")
for pd in 0 1; do
    bin="$rel/k2rt-sched-$pd"
    "${cc[@]}" -DK2RT_FIXED_PD="$pd" -DK2RT_CODE_AUDIT=1 "$src/worker.c" \
        backends/kl1/{xre,run}.c "$profile/libkl1hal.a" -L"$rel" -lk2rt \
        -L"$vendor/xre" -l:libxpurt.so.1 -lm -ldl -pthread -Wl,-z,defs -Wl,-rpath,'$ORIGIN' -o "$bin"
    LD_LIBRARY_PATH="$vendor/xre" ldd "$bin" | tee "$out/pd$pd.ldd"
    grep -F "libxpurt.so.1 => $vendor/xre/libxpurt.so.1 " "$out/pd$pd.ldd"
    grep -F "libk2rt.so => $rel/libk2rt.so " "$out/pd$pd.ldd"
done
sha256sum "$rel"/* runtime/*.rs "$src"/* backends/kl1/{xre,run}.c
for i in 1 2; do
    python3 -B -c "import sys;sys.path.insert(0,'tools/kl1');import lower;print(lower.arithmetic($i).replace('internal void @qproject','void @q$i'))" >"$mock/q$i.ll"
    clang -O2 -fPIC -Wno-override-module -c "$mock/q$i.ll" -o "$mock/q$i.o"
done
"${cc[@]}" -fPIC -Dxpu_set_device=legacy_set_device -Dxpu_current_device=legacy_current_device \
    -Dxpu_device_get_attr=legacy_get_attr -c tools/kl1/tests/mock_xre.c -o "$mock/common.o"
"${cc[@]}" -shared -fPIC "$src/mock_identity.c" "$mock"/{q1,q2,common}.o \
    -Wl,-z,defs -Wl,-soname,libxpurt.so.1 -o "$mock/libxpurt.so.1"
export LD_LIBRARY_PATH="$mock:$rel"
ldd "$rel/k2rt-sched-0" | grep -F "libxpurt.so.1 => $mock/libxpurt.so.1 "
FLEET_HOST_DIR="$rel" python3 -B "$src/test_fleet.py" -v
