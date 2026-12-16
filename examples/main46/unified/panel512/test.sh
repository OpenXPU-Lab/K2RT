#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
upstream=$(realpath "$1")
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
mkdir -p "$scratch/graph" "$scratch/owner"
cp "$upstream"/{qsa_direct.inc,qsa_selector.hpp} "$scratch/graph/"
cp "$upstream/../integration/qsa46.hpp" "$scratch/graph/"
cmp "$2/qsa_owner.inc" "$upstream/../integration/qsa_owner.inc"
cat > "$scratch/owner/resident.cpp" <<'EOF'
#include "owner.inc"
        head_load(model);
        rc(k2rt_v04_report_state(s,&ready_report)
EOF
python3 -IB "$upstream/apply_direct.py" owner "$scratch/owner"
cat > "$scratch/graph/moe-main41.h" <<'EOF'
    Qsa qsa_direct_=nullptr;
        qsa_direct_=nullptr;
    void compute_qsa_direct(qsa46::Panel &panel) {
        prepare();
        if (!qsa_direct_) qsa_direct_=symbol<Qsa>("k2rt46_qsa_direct_v1");
    }
EOF
python3 -IB "$here/stage.py" graph "$scratch/graph"
python3 -IB "$here/../ordered512/test_increment.py" "$here/../../../.." "$here" "$scratch/owner"
python3 -IB "$here/stage.py" owner "$scratch/owner"
python3 -IB - "$upstream/test_panel_dispatch.cpp" "$scratch/graph/test.cpp" <<'PY'
from pathlib import Path
import sys
src, dst=map(Path,sys.argv[1:])
s=src.read_text().split("int main() {")[0]
s=s.replace("v==0 || v==0x3c00","v==0 || v==0x3c00 || v==0x3800")
s=s.replace("return v?1.0f:0.0f;","return v==0x3800?0.5f:(v?1.0f:0.0f);")
s=s.replace("double sum=0;","double sum=0, mass=0;")
s=s.replace("sum+=p.v[c];", """const auto a=p.k[c*dim];
                    const auto b=std::exp(a/16.0);
                    sum+=b*p.v[c];
                    mass+=b;""")
s=s.replace("for (unsigned h=0;h<heads;++h)\n                std::fill_n", """for (unsigned h=0;h<heads;++h)
                for (unsigned c=0;c<qsa46::slots;++c)
                    p.scores[(h*rows+r)*qsa46::slots+c]=p.k[c*dim];
            for (unsigned h=0;h<heads;++h)
                std::fill_n""")
s=s.replace("static_cast<float>(sum/n)","static_cast<float>(sum/mass)")
s=s.replace("    for (unsigned i=0;i<count;++i)","    for (unsigned i=0;i<count;++i) k[i*dim*kv_heads]=(i%3==0)?0x3c00:0;\n    for (unsigned i=0;i<count;++i)",1)
s=s.replace("    int finish() { return 0; }","""    void compute_qsa_direct_tile(qsa46::Panel *p,size_t n) {
        assert(n>=2&&n<=16);
        for (size_t i=0;i<n;++i) {
            assert(p[i].q==p[0].q && p[i].qk==p[0].qk &&
                   p[i].sm==p[0].sm && p[i].pv==p[0].pv);
            compute_qsa_direct(p[i]);
        }
    }
    int finish() { return 0; }""")
s=s.replace("constexpr unsigned extent=256;","constexpr unsigned extent=544;")
s=s.replace("for (unsigned i=0;i<live;++i) std::fill_n(mask.begin()+i*extent,count,0.0f);",
"""for (unsigned i=0;i<live;++i)
        std::fill_n(mask.begin()+i*extent,count-live+1+i,0.0f);""")
s=s.replace("for (unsigned r=0;r<live;r+=8) for (unsigned c=0;c<count;c+=32) expected.push_back(std::min(32u,count-c));",
"""for (unsigned r=0;r<live;r+=8) {
        const auto peak=count-live+std::min(live,r+8);
        for (unsigned c=0;c<peak;c+=32) expected.push_back(std::min(32u,peak-c));
    }""")
s=s.replace("    const auto value=static_cast<float>((count+1)/2)/count;\n    for (const auto f:y) assert(std::abs(f-value)<2e-7);",
"""    for (unsigned r=0;r<live;++r) {
        const auto n=count-live+1+r;
        double sum=0,mass=0;
        for (unsigned c=0;c<n;++c) {
            const auto w=std::exp(c%3==0?1.0/16:0.0);
            sum+=(c%2==0)?w:0;
            mass+=w;
        }
        const auto value=static_cast<float>(sum/mass);
        for (unsigned i=0;i<dim*heads;++i) assert(std::abs(y[r*dim*heads+i]-value)<2e-7);
    }""")
s += """
int main() {
    setenv("K2RT46_QSA_DIRECT_512","1",1);
    for (auto stream:{false,true}) {
        if (stream) setenv("K2RT46_QSA_TILE_STREAM","1",1);
        test(32,1,true,true);
        test(129,5,true,true);
        test(257,17,true,true);
        test(512,32,true,true);
        try { test(513,32,true,true); assert(false); } catch(const std::runtime_error &) {}
    }
    auto result=qsa46::ranked(544,512,1,1,32,1,[](auto){return 0;},[](auto){return 1.0f;},
                             [](auto c,auto){return static_cast<int>(c);},[](auto){return 0;});
    assert(result.size()==33 && result[32]==544);
}
"""
dst.write_text(s)
PY
g++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all -I"$scratch/graph" "$scratch/graph/test.cpp" -o "$scratch/test"
"$scratch/test"


