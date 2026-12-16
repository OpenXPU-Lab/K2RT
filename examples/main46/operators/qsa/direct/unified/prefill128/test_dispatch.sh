#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
direct=$(cd "$here/../.." && pwd)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
python3 -IB - "$direct" "$scratch" <<'PY'
from pathlib import Path
import sys
root,tmp=map(Path,sys.argv[1:])
s=(root/"test_panel_dispatch.cpp").read_text()
base,mark,_=s.partition("int main() {")
assert mark
subs={
 "std::fill_n(mask.begin()+i*extent,count,0.0f);":"std::fill_n(mask.begin()+i*extent,count-live+1+i,0.0f);",
 "for (unsigned r=0;r<live;r+=8) for (unsigned c=0;c<count;c+=32) expected.push_back(std::min(32u,count-c));":
 """for (unsigned r=0;r<live;r+=8) {
        const auto peak=count-live+std::min(live,r+8);
        for (unsigned c=0;c<peak;c+=32) expected.push_back(std::min(32u,peak-c));
    }""",
 "const auto value=static_cast<float>((count+1)/2)/count;\n    for (const auto f:y) assert(std::abs(f-value)<2e-7);":
 """for (unsigned r=0;r<live;++r) {
        const auto visible=count-live+1+r;
        const auto value=static_cast<float>((visible+1)/2)/visible;
        for (unsigned i=0;i<dim*heads;++i)
            assert(std::abs(y[r*dim*heads+i]-value)<2e-7);
    }""",
}
for old,new in subs.items():
    assert base.count(old)==1,old
    base=base.replace(old,new)
(tmp/"test.cpp").write_text(base+"""
int main() {
    test(32,9,true,true);
    test(64,17,true,true);
    test(32,32,true,true);
    test(64,32,true,true);
    test(96,32,true,true);
    test(128,32,true,true);
    std::puts("wide prefill callback: six causal-mask cases, including the four 32-row tiles");
}
""")
PY
g++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all \
    -I"$direct" -I"$direct/../integration" "$scratch/test.cpp" -o "$scratch/test"
"$scratch/test"
