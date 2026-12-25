# SPDX-License-Identifier: Apache-2.0
"""Apply on the disposable generated DUO56 component harness."""
import sys
from pathlib import Path
def edit(s,b,t):
    if s.count(b)!=1:raise ValueError(b)
    return s.replace(b,t)
op=sys.argv[1]
if op not in ('ffn','qkv'):raise ValueError(op)
ff=op=='ffn'
p=Path('bench.cpp')
a=p.read_text()
i=a.index('        const std::string order=')
a=a[:i]+('' if ff else '        kunlun::Kernel kernel;\n')+a[i:]
a=edit(a,'    int runs=0;',r'''    int runs=0;
    const char* pair_option=std::getenv("K2RT_QUEUE56_PAIR");
    require(!pair_option || !std::strcmp(pair_option,"1") || !std::strcmp(pair_option,"0"),"pair option");
    const bool pair=pair_option && !std::strcmp(pair_option,"1");
    kunlun::QueueBranch56 v{};
    v.runtime=&kunlun::runtime_mutex();
    v.width=WIDTH;v.pair=pair;
    v.x={address(ctx->x,0),ctx->x.bytes,guard_bytes};
    for(int j=0;j<3;j++){
        const auto o=out[INDEX];
        v.y[j]={address(ctx->y,0),cursor,uintptr_t(o.data)-uintptr_t(address(ctx->y,0))};
        v.packed[j]={address(w[j]->span,0),w[j]->span.bytes,guard_bytes};
        v.w[j]=w[j]->native.get();v.weight_generation[j]=v.w[j]->generation();
    }
    H_VIEW
    std::vector<kunlun::QueueReport56> evidence;
    evidence.reserve(27);'''.replace('WIDTH','ff' if ff else 'kv').replace('INDEX','j==2?3:j' if ff else 'j').replace('H_VIEW',
        'v.h={address(ctx->y,0),cursor,uintptr_t(out[2].data)-uintptr_t(address(ctx->y,0))};' if ff else ''))
i=a.index('            using Mode=')
j=a.index('            phase(',i)
a=a[:i]+a[j:]
i=a.index('            const auto counts=')
j=a.index('            read_ns+=',i)
a=a[:i]+r'''            phase(arm=='A'?"OPduo56_A":arm=='B'?"OPduo56_B":"OPduo56_C");
            v.generation=uint64_t(runs)+1;v.segmented=arm=='B';
            kunlun::QueueReport56 r{};
            bool ok=false;
            const auto elapsed=ns([&]{
                if(arm=='A')ok=f::run(*ctx->workspace,KERNELweights,call)==f::Status::ok;
                else ok=kunlun::common_q4_queue56(*ctx->workspace,kernel,v,r);
            });
            require(ok,"branch preflight miss");
            phase("OPduo56_read");
            if(arm!='A'){
                const unsigned generic=GEN-unsigned(pair);
                require(r.generation==v.generation && r.completed==r.submitted &&
                    r.generic==generic && r.quant==QUANT && r.wave==WAVE && r.glu==WAVE &&
                    r.submitted==r.generic+r.quant+r.wave+r.glu &&
                    r.waits==(v.segmented?generic+2*WAVE:1u),"queue evidence");
            }
            evidence.push_back(r);
            const auto post=ctx->workspace->activation_statistics();
            require(ctx->workspace->statistics().calls==prev+3 && pre.rejected_calls==post.rejected_calls &&
                pre.prepare_calls==post.prepare_calls && pre.prepared_matmuls==post.prepared_matmuls,
                "activation counts");
'''.replace('KERNEL','kernel,' if ff else '').replace('OPduo',op+'duo').replace('GEN','2u' if ff else '3u').replace('QUANT','2u' if ff else '1u').replace('WAVE','1u' if ff else '0u')+a[j:]
i=a.index(r'        <<",\"arms\"')
j=a.index('    for(size_t i=0;i<events',i)
a=a[:i]+r'''        <<",\"arms\":[\"original\",\"segmented\",\"tail\"],\"pair\":"<<int(pair)<<",\"reports\":[";
    for(size_t i=0;i<evidence.size();++i){
        auto r=evidence[i];
        std::cout<<(i?",":"")<<"["<<r.generation<<","<<r.submitted<<","<<r.completed<<","<<r.waits
                 <<","<<r.quant<<","<<r.generic<<","<<r.wave<<","<<r.glu<<"]";
    }
    std::cout<<"],\"events\":[";
'''+a[j:]
p.write_text(a.replace(op+'duo56',op+'queue56'))
p=Path('build.sh')
p.write_text(p.read_text().replace(op+'duo56',op+'queue56'))
