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
gg,dense,duo=map(Path,sys.argv[1:])
c=dense/'dense_q4.cpp'
h=dense/'k2rt_dense_q4.h'
e=dense/'exports.map'
o=gg/'k2rt-owner.inc'
s=gg/'ggml-kunlun.cpp'
pin(c,'dbb4ec9eff5bee190130c8cc318023f445a9d54fa72d642d59dd67430c4f75c3')
pin(h,'fbf5b7b035fa255ba190323fc9c8814bc71259d0fcc45ddf7e28602b22a41970')
pin(o,'17d16dc2a3a7392f76b2cad7cedcc2ce4e173b9bc892d556981fc4b6cdc7aec6')
pin(gg/'k2rt-dispatch.inc','e2732c2e4673f100e3535f621d6d39a3810580e08a2aa39ef772d522b2681a42')
def save(p,t):p.write_bytes(t.encode())
for item in ('k2rt_dense_group56.h','group56.inc'):
    shutil.copyfile(d/item,dense/item)
shutil.copyfile(duo/'ffn56.hpp',dense/'ffn56.hpp')
shutil.copyfile(d/'k2rt-group.inc',gg/'k2rt-group.inc')
save(c,c.read_text()+'\n#include "group56.inc"\n')
save(e,e.read_text()+'\nK2RT_DENSE_GROUP56_1.0 {\n    global: k2rt_dense_group56_get_api;\n} K2RT_DENSE_Q4_1.0;\n')
a=o.read_text()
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
a=edit(a,'        GGML_ASSERT(stats.submissions == ordinary[0] + ordinary[1] && !stats.failed &&',r'''        const size_t grouped=captures[0]+captures[1]+2*(duo_gu+duo_kv);
        GGML_ASSERT(stats.submissions == ordinary[0] + ordinary[1] + grouped && !stats.failed &&''')
a=edit(a,'        shared = nullptr;',r'''        if(group_mode){
            GGML_ASSERT(calls>=stats.submissions+lease[0]+lease[1]);
            std::fprintf(stderr,"K2RT_GROUP56 mode=%d capture_pp=%zu capture_m1=%zu gu=%zu kv=%zu "
                         "meta=%zu declines=%zu grouped=%zu dense_submissions=%zu calls=%zu\n",
                         group_mode,captures[1],captures[0],duo_gu,duo_kv,meta_skip,group_declines,
                         grouped,size_t(stats.submissions),size_t(calls));
        }
        shared = nullptr;''')
save(o,a)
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
save(s,a)
