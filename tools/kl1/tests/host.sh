#!/usr/bin/env bash
# Exercise the already linked runner with an isolated test-only SDK substitute.
set -euo pipefail
out=$(realpath "$1")
headers=$(realpath "$2")
tests=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
export PYTHONDONTWRITEBYTECODE=1
opts=()
if [[ ${K2RT_ROWS16:-0} == 1 ]]; then opts+=(-DK2RT_ROWS16=1); fi
for n in 1 2; do
    python3 - "$n" "$tests" <<'PY'
import pathlib, sys, os
n=int(sys.argv[1])
sys.path.insert(0,str(pathlib.Path(sys.argv[2]).parent))
import lower,rows16
if os.environ.get("K2RT_ROWS16")=="1":
    code=rows16.worker(n).replace("internal void @rows16_project","void @rows16_project")
else:
    code=lower.arithmetic(n).replace("internal void @qproject",f"void @q{n}")
pathlib.Path(f"q{n}.ll").write_text(code+"\n")
PY
    clang -O2 -fPIC -Wno-override-module -c "q$n.ll"
    if [[ ${K2RT_ROWS16:-0} == 1 ]]; then
        g++ -std=c++11 -DSTAGE="$n" -O2 -Wall -Wextra -Werror -fPIC -c "$tests/rows_host.cc" -o "rows$n.o"
        opts+=("rows$n.o")
    fi
done
gcc -std=c11 -Wall -Wextra -Werror -O2 -fPIC -isystem "$headers" -I"$out" -I"$tests/../../../include" -shared "$tests/mock_xre.c" \
    "${opts[@]}" q1.o q2.o -Wl,-z,defs -Wl,-soname,libxpurt.so.1 -o libxpurt.so.1
sha256sum "$out"/{k2rt-kl1,libk2rt.so} "$tests"/{mock_xre.c,check.py,host.sh} libxpurt.so.1
python3 "$tests/check.py" "$out/k2rt-kl1" "$tmp"
if [[ ${K2RT_ROWS16:-0} == 1 && -n ${K2RT_OPTDIGITS:-} ]]; then
    LD_LIBRARY_PATH="$tmp:$out" python3 "$tests/rows_model.py" "$tmp/libxpurt.so.1" \
        "$out/libk2rt-kl1.so" "$K2RT_OPTDIGITS" "$out/rows-model.json" 2>"$out/rows-model.stderr"
fi
if [[ -f "$out/libk2rt-kl1.so" ]]; then
    gcc -std=c11 -Wall -Wextra -Werror -O2 -I"$tests/../../../include" \
        -I"$tests/../../../backends/kl1" "$tests/lifetime.c" -L"$out" -lk2rt-kl1 -lk2rt \
        -Wl,-rpath-link,"$tmp" -o ./lifetime
    LD_LIBRARY_PATH="$tmp:$out" ./lifetime
fi
if [[ -n ${K2RT_TEST_SETTER:-} ]]; then
    probe=$(realpath "$K2RT_TEST_SETTER")
    cmp "$out/libk2rt.so" "$probe/libk2rt.so"
    cmp "$out/libk2rt-kl1.so" "$probe/libk2rt-kl1.so"
    bash "$tests/build_setter.sh" "$probe" "$headers" "$tmp"
    LD_LIBRARY_PATH="$tmp:$probe" ldd "$probe/k2rt-setter"
    for reject in first second; do
        for route in native hal; do
            mkdir "$probe/$route-$reject"
            (cd "$probe/$route-$reject"
             LD_LIBRARY_PATH="$tmp:$probe" K2RT_TEST_FAULT=allow-partial-wait \
               "$probe/k2rt-setter" "$route" "$reject")
        done
    done
fi
if [[ -n ${K2RT_TEST_SINE:-} ]]; then
    example="$tests/../../../examples/third_party"
    export LD_LIBRARY_PATH="$tmp:$out"
    # Only a temporary copy of the two product libraries is linked here.
    cp "$out"/{libk2rt.so,libk2rt-kl1.so} "$tmp/"
    gcc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all \
        -I"$tests/../../../tensor" -I"$tests/../../../include" "$example/test_requantize.c" -o ./quant-test
    ./quant-test
    bash "$example/build.sh" "$tmp"
    for route in native hal; do
        ./sine "$route" all "$route.bin" 2>"$route.log"
        python3 "$example/check.py" "$K2RT_TEST_SINE/reference.bin" "$route.bin"
        cp "$route.bin" "$K2RT_TEST_SINE/$route.bin"
    done
    if [[ -f "$out/libk2rt-kl1-trace.so" ]]; then
        cp "$out/libk2rt-kl1-trace.so" "$tmp/"
        bash "$example/build.sh" "$tmp" libk2rt-kl1-trace.so
        python3 "$example/check_trace.py" "$tmp" "$K2RT_TEST_SINE/reference.bin"
        mkdir -p "$K2RT_TEST_SINE/device"
        cp ./sine "$K2RT_TEST_SINE/device/"
    fi
fi
