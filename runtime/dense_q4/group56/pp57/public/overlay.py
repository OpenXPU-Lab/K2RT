# SPDX-License-Identifier: Apache-2.0
"""Apply inside the disposable rendered ROOTS56/d + FFN57 tree."""
from pathlib import Path
import sys,shutil
gg,src=map(Path,sys.argv[1:])
d=Path(__file__).resolve().parent
def edit(p,key,f):
    s=p.read_text()
    if s.count(key)!=1:raise ValueError(key)
    p.write_text(s.replace(key,f))
def after(p,k,x):edit(p,k,k+'\n'+x)
def before(p,k,x):edit(p,k,x+'\n'+k)
for name in ['pp-stats.inc','pp-graph.inc']:
    shutil.copyfile(d/name,gg/('k2rt-'+name))
h=src/'k2rt_dense_group56.h'
before(h,'k2rt_status k2rt_dense_group56_get_api(','''enum { K2RT_GROUP_PP57=4 };
__attribute__((visibility("default")))
k2rt_status k2rt_dense_pp57_scope(k2rt_dense_q4 *,uint32_t);''')
after(src/'exports.map','} K2RT_DENSE_GROUP56_1.0;', '''K2RT_DENSE_PP57_1.0 {
    global: k2rt_dense_pp57_scope;
} K2RT_DENSE_FFN57_1.0;''')
c=src/'dense_q4.cpp'
before(c,'struct __attribute__((visibility("hidden"))) k2rt_dense_q4 {',(d/'ticket.inc').read_text())
after(c,'    bool root_session = false;', '    Ticket57 ticket;')
b=src/'group56.inc'
after(b,'    const auto n=p->columns,m=p->rows;','    const bool pp=p->op==K2RT_GROUP_PP57;')
edit(b,'    if((!capture && !gu && !kv) || (!capture && m!=1) ||','''    if(pp){
        if(!ctx->ticket.active || m<2 || (n!=256 && n!=5632 && n!=6144))return K2RT_UNSUPPORTED;
    }else if((!capture && !gu && !kv) || (!capture && m!=1) ||''')
edit(b,'if(capture && (!empty_span','if((capture || pp) && (!empty_span')
edit(b,'(capture && (tokens->y','((capture || pp) && (tokens->y')
edit(b,'count=capture?1:2;', 'count=(capture || pp)?1:2;')
after(b,'    const auto calls=ws.statistics().calls;',(d/'consume.inc').read_text())
before(b,'    ctx->info.submissions+=count;', '''    if(ticket.active && capture && m>1)ticket.capture(*p,token);''')
b.write_text(b.read_text()+'\n'+(d/'scope.inc').read_text())
o=gg/'k2rt-owner.inc'
after(o,'#include "k2rt-branch.inc"','#include "k2rt-pp-stats.inc"')
after(o,'    Branch57 branch;','    PP57 pp;')
after(o,'            branch.setup(group_mode);','            pp.setup(group_mode);')
after(o,'        branch.finish();','        pp.finish();')
edit(o,'+ 3*branch.hits &&','+ 3*branch.hits + pp.hits &&')
s=gg/'ggml-kunlun.cpp'
after(s,'#include "k2rt-ffn57.inc"','#include "k2rt-pp-graph.inc"')
after(s,'        ActivationGraphScope activation_scope(c,graph);','        ScopePP57 pp_scope(c->common);')
before(s,'            if(k2g_execute(c,graph,i,t))continue;','            if(k2p_execute(c,t))continue;')
