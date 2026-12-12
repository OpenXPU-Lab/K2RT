#!/usr/bin/env bash
set -euo pipefail
out=$(realpath "$1")
p=runtime/pipeline
export LD_LIBRARY_PATH="$out/bin"
g++ -std=c++17 -Wall -Wextra -Werror -O2 -Iinclude "$p/api_test.cpp" "$out/mock/pipeline.o" \
    -L"$out/bin" -lk2rt -l:libcrypto.so.3 -o "$out/mock/api"
"$out/mock/api"
python3 -Bu "$p/test.py" "$out/mock/cli"
sha256sum "$p/"{test.sh,test.py,api_test.cpp,verify.py} tensor/card_reduce/reference.sha256
