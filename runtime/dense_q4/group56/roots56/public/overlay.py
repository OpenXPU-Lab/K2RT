# SPDX-License-Identifier: Apache-2.0
"""Apply only on disposable copies, after the queue and K2RT bridge patches."""
import sys,shutil
from pathlib import Path
from hashlib import sha256
def edit(s,old,new):
    if s.count(old)!=1:raise ValueError(old)
    return s.replace(old,new)
def pin(p,h):
    if sha256(p.read_bytes()).hexdigest()!=h:raise ValueError(str(p))
d=Path(__file__).resolve().parent
gg,dense,duo=map(Path,sys.argv[1:4])
c=dense/'dense_q4.cpp'
h=dense/'k2rt_dense_q4.h'
e=dense/'exports.map'
o=gg/'k2rt-owner.inc'
s=gg/'ggml-kunlun.cpp'
original=Path(sys.argv[4]) if len(sys.argv)==5 else d.parent.parent/'graph'/'public'
pin(original/'group56.inc','27c49171cfac8c63ae2b6e2d64a8e7bdac5d6e46017b41f753c05170fd3f38ff')
pin(original/'k2rt-group.inc','3e2b5059a4ea1a9b7329c5053a77dda0ba721996be7ebccea63c337d5779bd29')
pin(original/'k2rt_dense_group56.h','f2c76fd3c39ec18af711fc084162d3aa0d642f021c31bb3d433ed89322c80b80')
pin(duo/'ffn56.hpp','ef8f1870ccd0988f2ecb82e24fca73104fe2fe621e32ce20d057893bf7111d6d')
pin(gg/'k2rt-dispatch.inc','e2732c2e4673f100e3535f621d6d39a3810580e08a2aa39ef772d522b2681a42')
def save(p,t):p.write_bytes(t.encode())
def require(v,msg):
    if not v: raise ValueError(msg)

a=o.read_text()
f=s.read_text()
lib=c.read_text()
api=h.read_text()
roots='k2rt_dense_q4_api_v12' in api
scratch='K2Scratch scratch;' in a
model='Q4ModelSlot common_weight[2]' in f
require('k2rt_dense_q4_api_v11' in api and 'group56.inc' not in lib and
        'K2RT_DENSE_GROUP56' not in e.read_text() and 'k2rt-group.inc' not in f,'wrong parent')
require(not scratch or roots,'scratch requires 1.2')
require(scratch==('k2rt_dense_root_v1 scratch_root' in f),'partial scratch')
require(not model or (scratch and 'model-weight.inc' in lib and 'k2rt-model-weight.inc' in f),'partial model')
native=(original/'group56.inc').read_text()
shim=(original/'k2rt-group.inc').read_text()
header=(original/'k2rt_dense_group56.h').read_text()
native=edit(native,'    const bool ok=capture ?', '''    const auto h0=kunlun::common_q4_counts56().handoffs;
    const auto d0=kunlun::common_q4_duo56_count();
    const auto calls=ws.statistics().calls;
    const bool ok=capture ?''')
native=edit(native,'    if(!ok)return failure(ctx,K2RT_BACKEND);','''    if(!ok || kunlun::common_q4_counts56().handoffs!=h0+capture ||
       kunlun::common_q4_duo56_count()!=d0+!capture ||
       ws.statistics().calls!=calls+count)return failure(ctx,K2RT_BACKEND);''')
if roots:
    for key in ['root_contains_or_disjoint','auto find_root(','root.range.owner == token.owner',
                'root.range.id == token.id','it->range.address + guard_bytes,it->logical,offset,0,0']:
        require(key in lib,'root semantics: '+key)
    header=edit(header,'k2rt_status k2rt_dense_group56_get_api(', (d/'root-api.h').read_text()+
                '\nk2rt_status k2rt_dense_group56_get_api(')
    native=edit(native,'int group56_impl(k2rt_dense_q4* ctx,const k2rt_dense_group56* p) {',
        (d/'native.inc').read_text()+'''
int group56_impl(k2rt_dense_q4* ctx,const k2rt_dense_group56* p,
                 const k2rt_group_roots56* tokens=nullptr) {''')
    native=edit(native,'|| ctx->arena ||','|| bool(ctx->arena)!=bool(tokens) ||')
    native=edit(native,'    f::detail::Ranges ranges;', '''    if(tokens && (!group_view56(ctx,tokens->x,p->x,input) ||
                  (capture && (tokens->y[1].owner || tokens->y[1].id))))return K2RT_INVALID;
    f::detail::Ranges ranges;''')
    native=edit(native,'        y[i]=reinterpret_cast<void*>(output.begin);','''        if(tokens && (!group_view56(ctx,tokens->y[i],p->y[i],output) ||
                      !group_view56(ctx,{},r.packed,weight) ||
                      !group_scales56(ctx,uintptr_t(w[i]->w8_scales_data()),4ULL*n)))return K2RT_INVALID;
        y[i]=reinterpret_cast<void*>(output.begin);''')
    native=edit(native,'int group56_run(','''int group56_checked(k2rt_dense_q4* ctx,const k2rt_dense_group56* v,
                    const k2rt_group_roots56* tokens) {
    if(!owns(ctx))return K2RT_OWNER;
    if(!tokens)return K2RT_INVALID;
    return controlled([&]{return group56_impl(ctx,v,tokens);},ctx);
}
int group56_run(''')
    native=edit(native,'    if(r->major!=1 || r->minor_min!=0', '''    if(r->major==1 && r->minor_min<=1 && r->minor_max>=1 &&
       r->table_capacity>=sizeof(k2rt_dense_group56_api_v11)){
        const k2rt_dense_group56_api_v11 next{{1,1,sizeof(next),0,group56_run},group56_checked};
        std::memcpy(out,&next,sizeof next);*written=sizeof next;return K2RT_OK;
    }
    if(r->major!=1 || r->minor_min!=0''')
a=edit(a,"    bool requested = false;",'''    bool requested = false;
    k2rt_dense_group56_api group_api{};
    int group_mode=0;
    uint64_t snapshot=0;
    size_t captures[2]={},duo_gu=0,duo_kv=0,meta_skip=0,group_declines=0;''')
a=edit(a,'        requested = true;',r'''        requested = true;
        const char* mode=std::getenv("K2RT_KL1_GROUP");
        if(mode && std::strcmp(mode,"0")){
            group_mode=!std::strcmp(mode,"capture") ? 1 : !std::strcmp(mode,"duo") ? 2 : 0;
            GGML_ASSERT(group_mode);
            k2rt_request r{1,0,0,0,sizeof(group_api)};
            uint32_t n=0;
            require(k2rt_dense_group56_get_api(&r,&group_api,&n),"group-api");
            GGML_ASSERT(n==sizeof(group_api) && group_api.major==1 && !group_api.minor &&
                        group_api.bytes==n && !group_api.reserved && group_api.run);
            for(const char* key:{"KUNLUN_Q4_ACT_PROFILE","KUNLUN_HPC55_M1","KUNLUN_HPC55_LOW"}){
                auto p=std::getenv(key);if(p && std::strcmp(p,"0"))group_mode=0;
            }
            for(const char* key:{"KUNLUN_V7_GEMV","KUNLUN_V7_WAVE102","KUNLUN_W8_PP","KUNLUN_W8_PT","KUNLUN_W8_QUANT_SDNN"}){
                auto p=std::getenv(key);if(p && !std::strcmp(p,"0"))group_mode=0;
            }
            auto row=std::getenv("KUNLUN_W8_PERROW");
            if(row && (!std::strcmp(row,"none") || !std::strcmp(row,"down")))group_mode=0;
            if(!group_mode)std::fprintf(stderr,"K2RT_GROUP56_BYPASS reason=policy\n");
        }''')

a=edit(a,'    k2rt_dense_group56_api group_api{};', '''    k2rt_dense_group56_api group_api{};
    size_t group_attempts=0,group_misses=0,group_models=0,group_rx=0,group_ry=0;''')
a=edit(a,'        GGML_ASSERT(stats.submissions == ordinary[0] + ordinary[1] &&',
       '''        const size_t grouped=captures[0]+captures[1]+2*(duo_gu+duo_kv);
        GGML_ASSERT(stats.submissions == ordinary[0] + ordinary[1] + grouped &&''')
a=edit(a,'        shared = nullptr;',r'''        if(group_mode){
            const size_t groups=captures[0]+captures[1]+duo_gu+duo_kv;
            GGML_ASSERT(group_attempts==groups+group_misses && group_models<=grouped &&
                        group_rx<=groups && group_ry<=grouped &&
                        calls>=stats.submissions+lease[0]+lease[1]);
            std::fprintf(stderr,"K2RT_GROUP56_PROOF attempts=%zu misses=%zu groups=%zu "
                         "borrowed=%zu root_x=%zu root_y=%zu\n",group_attempts,group_misses,
                         groups,group_models,group_rx,group_ry);
            std::fprintf(stderr,"K2RT_GROUP56 mode=%d capture_pp=%zu capture_m1=%zu gu=%zu kv=%zu "
                         "meta=%zu declines=%zu grouped=%zu dense_submissions=%zu calls=%zu\n",
                         group_mode,captures[1],captures[0],duo_gu,duo_kv,meta_skip,group_declines,
                         grouped,size_t(stats.submissions),size_t(calls));
        }
        shared = nullptr;''')

shim=edit(shim,'    if(!k2g_bind(c,t,x,n,m,v,0)){++g.group_declines;return false;}',
    '''    ++g.group_attempts;
    if(!k2g_bind(c,t,x,n,m,v,0)){++g.group_misses;++g.group_declines;return false;}''')
shim=edit(shim,'    if(kv && !b)return false;','    if(kv && !b){++g.group_misses;return false;}')
submit='    K2Bridge::require(g.group_api.run(g.handle,&v),"group56");'
if scratch:
    a=edit(a,'    k2rt_dense_group56_api group_api{};','''    k2rt_dense_group56_api group_api{};
    k2rt_dense_group56_api_v11 group_checked{};''')
    a=edit(a,'            if(!group_mode)std::fprintf', '''            if(group_mode && scratch.capacity){
                k2rt_request req{1,1,1,0,sizeof(group_checked)};
                require(k2rt_dense_group56_get_api(&req,&group_checked,&n),"group-roots");
                GGML_ASSERT(n==sizeof(group_checked) && group_checked.base.major==1 &&
                    group_checked.base.minor==1 && group_checked.base.bytes==n &&
                    !group_checked.base.reserved && group_checked.run_roots);
            }
            if(!group_mode)std::fprintf''')
    shim=(d/'front.inc').read_text()+'\n'+shim
    shim=edit(shim,submit,'''    if(g.scratch.capacity){
        k2rt_group_roots56 proof{};
        proof.x=group_token56(g,x);
        proof.y[0]=group_token56(g,t);
        if(b)proof.y[1]=group_token56(g,b);
        K2Bridge::require(g.group_checked.run_roots(g.handle,&v,&proof),"group56-roots");
        g.group_rx+=bool(proof.x.id);
        g.group_ry+=bool(proof.y[0].id)+bool(proof.y[1].id);
    }else K2Bridge::require(g.group_api.run(g.handle,&v),"group56");''')
    shim=edit(shim,'    auto& ref=*p->common_weight[0];','''    if(buffer_of(w)->type->scratch)return false;
    auto& ref=*p->common_weight[0];''')
if model:
    shim=(d/'model.inc').read_text()+'\n'+shim
    shim=edit(shim,'    auto& ref=*p->common_weight[0];','''    group_weight56(p,w);
    auto& ref=*p->common_weight[0];''')
    shim=edit(shim,'    const size_t count=b?2:1;', '''    g.group_models+=group_adopted56(t)+(b && group_adopted56(b));
    const size_t count=b?2:1;''')
owner=a
a=s.read_text()
for key,extra in (('#include "k2rt_dense_q4.h"','#include "k2rt_dense_group56.h"'),
                  ('#include "k2rt-dispatch.inc"','#include "k2rt-group.inc"'),
                  ('    ctx->activation.enabled=activation_share_enabled();','''    if(ctx->common.group_mode && !ctx->activation.enabled){
        std::fprintf(stderr,"K2RT_GROUP56_BYPASS reason=share-disabled\\n");
        ctx->common.group_mode=0;
    }''')):
    a=edit(a,key,key+'\n'+extra)
key='            if(pair_scope.execute(t))'
a=edit(a,key,'            if(k2g_execute(c,graph,i,t))continue;\n'+key)

save(o,owner)
save(s,a)
save(gg/'k2rt-group.inc',shim)
save(dense/'k2rt_dense_group56.h',header)
save(dense/'group56.inc',native)
shutil.copyfile(duo/'ffn56.hpp',dense/'ffn56.hpp')
save(c,lib+'\n#include "group56.inc"\n')
save(e,e.read_text()+'\nK2RT_DENSE_GROUP56_1.0 {\n    global: k2rt_dense_group56_get_api;\n} K2RT_DENSE_Q4_1.0;\n')
print('GROUP56 capabilities',dict(roots=roots,scratch=scratch,model=model))
