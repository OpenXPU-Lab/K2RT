#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
root=$(realpath -e "$1")
kl=$(realpath -e "$2")
layer=$(realpath -e "$3")
src=$(realpath -e "$4")
rust=$(realpath -e "$5")
cd "$(mktemp -d)"
python3 -IB - "$layer" "$src" "$d" <<'PY'
import sys
from pathlib import Path
layer,src,d=map(Path,sys.argv[1:])
mock=(layer/'mock_test.cpp').read_text()
base=(d/'../../graph/public/mock-api.inc').read_text()
def replace(s,a,b):
    if s.count(a)!=1: raise ValueError(a)
    return s.replace(a,b)
mock=replace(mock,'int main() {','void base_tests() {')
for name in ['v7_wave102','v7_wave60','v7_ready']:
    if 'CommonQ4Weight::'+name in mock:
        base='\n'.join(x for x in base.splitlines() if 'CommonQ4Weight::'+name not in x)
base=replace(base,'static int entries=0;', '''static int entries=0,lose=0;
static uint64_t duo=0,handoff=0;
First56Counts common_q4_counts56(){return {0,0,0,0,handoff};}
uint64_t common_q4_duo56_count(){return duo;}''')
base=replace(base,'    *l.impl_={g,m,x};return true;', '''    if(lose!=1)++handoff;
    *l.impl_={g,m,x};return true;''')
base=replace(base,'    common_q4_matmul(s,id,y1,w1,x,1,InputType::f32);','''    if(lose!=2)++duo;
    if(lose!=3)common_q4_matmul(s,id,y1,w1,x,1,InputType::f32);''')
extra='''
        for(int missed:{1,2,3}){
            assert(!v.open_device(&config,&c));lose=missed;
            int was=entries;
            assert(g.run(c,missed==1?&cap:&gu)==K2RT_BACKEND);
            assert(entries==was+1);
            assert(!v.base.stats(c,&stats)&&!stats.submissions&&stats.failed==K2RT_BACKEND);
            assert(g.run(c,&gu)==K2RT_FAILED&&entries==was+1);
            assert(v.base.close(&c)==K2RT_BACKEND&&!c);
            lease.reset();lose=0;
        }
        puts("PASS missing handoff, missing DUO, partial projection rejected and sticky");
'''
if 'k2rt_dense_q4_api_v12' in (src/'k2rt_dense_q4.h').read_text():
    extra+=(d/'root-test.inc').read_text()
if (src/'k2rt_model_q4.h').exists():extra='#define MODEL56_TEST\n'+extra
base=replace(base,'    }\n    free(external);',extra+'\n    }\n    free(external);')
Path('test.cpp').write_text(mock+'\n'+base+'\n')
PY
"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -pthread -I"$src" \
  -I"$root/include" -I"$root/runtime/admission" -isystem "$kl/include" -isystem "$XRE/include" \
  "$src/dense_q4.cpp" test.cpp "$root/runtime/native_arena/arena.cpp" \
  -L"$rust" -Wl,-rpath,"$rust" -lk2rt -o test
./test
