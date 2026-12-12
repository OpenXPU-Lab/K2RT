#!/usr/bin/env bash
# From K2RT root. Only the logical worker mock and generated XRE test double.
set -euo pipefail
fixed=$(realpath "$1")
mock=$(realpath "$2")
headers=$(realpath "$3")
out=$(realpath "$4")
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
grep -aq K2RT_MOCK_FAIL "$mock/k2rt-card-worker"
cp "$mock/"{libk2rt.so,libk2rt_card.so,k2rt-card-worker} "$fixed/libk2rt-kl1.so" "$build/"
chmod +x "$build/k2rt-card-worker"
export LD_LIBRARY_PATH="$build"
ldd "$build/k2rt-card-worker" > "$out/worker.ldd"
if grep -E 'libxpurt|libxpuapi|not found' "$out/worker.ldd"; then exit 1; fi
for n in 1 2; do
    python3 -B -c "import sys;sys.path.insert(0,'tools/kl1');import lower;print(lower.arithmetic($n).replace('internal void @qproject','void @q$n'))" > "$build/q$n.ll"
    clang -O2 -fPIC -Wno-override-module -c "$build/q$n.ll" -o "$build/q$n.o"
done
cflags=(-std=c11 -O2 -Wall -Wextra -Werror)
cc "${cflags[@]}" -fPIC -shared -I"$fixed" -isystem "$headers" tools/kl1/tests/mock_xre.c "$build/"{q1,q2}.o -Wl,-z,defs,-soname,libxpurt.so.1 -o "$build/libxpurt.so.1"
cc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude -Ibackends/kl1 -c tensor/matmul_integer.c -o "$build/int.o"
cxxflags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -Iinclude -Ibackends/kl1)
g++ "${cxxflags[@]}" tensor/w8a8/{w8a8,check}.cpp "$build/int.o" -L"$build" -lk2rt_card -lk2rt-kl1 -o "$build/check"
ldd -r "$build/check" > "$out/check.ldd"
grep -F "libxpurt.so.1 => $build/libxpurt.so.1 " "$out/check.ldd"
if grep -E 'not found|undefined symbol|libxpuapi' "$out/check.ldd"; then exit 1; fi
sha256sum "$build/"{check,libxpurt.so.1,k2rt-card-worker,libk2rt.so,libk2rt_card.so,libk2rt-kl1.so} > "$out/inputs.sha256"
if [[ $# == 5 ]]; then
    data=$(realpath "$5")
    (
        cd "$data"
        sha256sum -c <<'PINS'
4ef950d599b1e98c647fce15d8837ec9e19ad261c87f921b8f1a1f5c6eb87ae1  q3/weight.row
a0b2b702934ce4b5f6082a8308795b30adf5abd2788d8709dd30115901915798  q3/weight_scale.row
c56f0fc31adf5854ba6ae87c3097c8f060c15a67b1632a35b5b36b06d2154b33  q25/weight.row
c9d6b6fed7230aadc246ad8ce3e91fc6fc626bcb7a6f7ebbc713cacb785821af  q25/weight_scale.row
4b74a37592232fe881927b62abe806d0eed033eb2271a5188eb77ac316523436  q25/bias.row
PINS
    )
    "$build/check" "$data"
else
    "$build/check"
fi
