# SPDX-License-Identifier: Apache-2.0
# Use the actual generated GROUP56/PP57 owner and graph, host Common stubs only.
from pathlib import Path
import sys
layer=Path(sys.argv[1])
s=Path('test.cpp').read_text().split('int main(){')[0]
def cut(x,a,b):return x[x.index(a):x.index(b,x.index(a))]
def edit(a,b):
    global s
    if s.count(a)!=1:raise ValueError(a)
    s=s.replace(a,b)
edit('uint64_t stamp=0;', '''uint64_t stamp=0;
    size_t chunks()const{return stamp!=0;}
    struct Chunk {void* values;void* scales;int first,rows,padded_rows,kp,components;size_t values_bytes,scales_bytes;};
    int rows=0;
    Chunk chunk(int)const{return {(void*)0x50000000,(void*)0x58000000,0,rows,rows,2048,2,
        size_t(rows)*4096,size_t(rows)*8+64};}''')
edit('int& runtime_mutex()', 'int wait(){return 0;}\nint& runtime_mutex()')
n=(layer/'dense_q4.cpp').read_text()
ff=(layer/'ffn56.hpp').read_text()
stub=Path(__file__).with_name('stub.inc').read_text()
stub=stub.replace('// TICKET',cut(n,'struct Ticket57 {','struct __attribute__'))
stub=stub.replace('// INTERVAL',cut(n,'struct DeviceInterval','int run_device_impl('))
stub=stub.replace('// VALID',cut(ff,'namespace k2rt::ffn56 {','// Caller holds')+'\n}')
stub=stub.replace('#include "group56.inc"',(layer/'group56.inc').read_text().replace('#include "ffn56.hpp"',''))
edit(cut(s,'static bool fail=false;','struct K2Bridge {'),stub)
edit('struct K2Bridge {','''#include "k2rt-pp-stats.inc"
struct K2Bridge {
    PP57 pp;''')
edit('1,1,32,0,run},via_root','1,1,32,0,group56_run},group56_checked')
edit('1,0,24,0,run','1,0,24,0,group56_run')
edit('log56.clear();','')
edit('#include "k2rt-group.inc"', '#include "k2rt-group.inc"\n#include "k2rt-pp-graph.inc"')
Path('pp.cpp').write_text(s+'\n#include "cases.inc"\n')
