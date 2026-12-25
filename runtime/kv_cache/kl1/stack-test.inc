// SPDX-License-Identifier: Apache-2.0
#include "k2rt_stack.h"
namespace {
struct Stack62 : Block {
    k2rt_stack_api_v1 table{};
    k2rt_stack_norm_v1 output{};
    k2rt_stack_plan_v1 joined{};
    k2rt_stack_progress_v1 made{};
    float gamma[2048]{};
    Stack62(unsigned dim,unsigned layers) : Block(dim) {
        cfg.layers=layers;
        k2rt_request v{1,0,0,0,sizeof(table)};
        uint32_t bytes=0;
        assert(!k2rt_stack_get_api(&v,&table,&bytes) && bytes==sizeof(table));
        for (unsigned j=0;j<2048;++j) gamma[j]=1.f+(j&1);
        // A large final epsilon makes a wrong row or bank observable even
        // when the synthetic activation is uniform across each input row.
        output={gamma,2048,268435456.f};
        assert(!table.plan(&cfg,l,layers,&output,&joined));
        assert(joined.private_bytes==joined.block.private_bytes+8192);
        assert(joined.scratch_bytes==plan.scratch_bytes+2*plan.h);
    }
    int start_all() {return table.open(ctx,&cfg,l,cfg.layers,&output,&cur);}
    void open_all() {
        gamma[450]=std::numeric_limits<float>::infinity();
        assert(start_all()==K2RT_INVALID && !cur.session);
        gamma[450]=1;
        assert(!start_all());
        auto pinned=more[0];
        assert(dense.base.base.unload(ctx,&pinned)==K2RT_BUSY && pinned==more[0]);
        assert(api.begin(ctx,&cur,0,1)==K2RT_INVALID && !cur.pending);
        assert(api.cancel(ctx,&cur)==K2RT_INVALID && api.commit(ctx,&cur)==K2RT_INVALID);
        k2rt_kv_stats_v1 stats{};
        assert(!api.stats(ctx,&cur,&stats) && stats.cold_bytes==joined.private_bytes);
        std::fill_n(gamma,2048,-9.f);
        output={};
        for (auto &v:norms) std::fill_n(v,2048,-99.f);
        for (auto &v:l) v={};
    }
    k2rt_stack_request_v1 setup(unsigned rows,unsigned mode) {
        where=cur.committed;
        plane_index=0;
        for (unsigned r=0;r<rows;++r) {
            std::fill_n(reinterpret_cast<float*>(base)+2048*r,2048,128.f+float(where+r));
            for (unsigned i=0;i<cfg.layers;++i) {
                expected[i][0][where+r]=half_marker(1.f+i);
                expected[i][1][where+r]=half_marker(4.f*(1+i));
            }
        }
        auto *dest=reinterpret_cast<float*>(base+(2u<<20));
        std::fill_n(dest,rows*2048+1,-5.f);
        projected_rows={-1}; glu_rows.clear();
        k2rt_stack_request_v1 r{sizeof(r),where,rows,mode,cfg.model_epoch,{root,0},{scratch,256},{}};
        if (mode!=K2RT_STACK_NONE) r.y={root,2u<<20};
        return r;
    }
    int call(const k2rt_stack_request_v1 &r) {return table.run(ctx,&cur,&r,&made);}
    void preflight() {
        const auto before=cur;
        const auto ew=ew_calls;
        const auto r=setup(17,K2RT_STACK_ALL);
        auto reject=[&](k2rt_stack_request_v1 bad) {
            assert(call(bad)!=K2RT_OK && !made.started && !made.committed);
            assert(ew_calls==ew && projected_rows.size()==1 && cur.revision==before.revision);
        };
        auto b=r; ++b.model_epoch; reject(b);
        b=r; ++b.position; reject(b);
        b=r; b.rows=0; reject(b);
        b=r; b.rows=130; reject(b);
        b=r; ++b.bytes; reject(b);
        b=r; b.selection=3; reject(b);
        b=r; b.selection=K2RT_STACK_NONE; reject(b);
        b=r; b.y={}; reject(b);
        b=r; b.y=b.x; reject(b);
        b=r; b.y=b.scratch; reject(b);
        b=r; b.x=b.scratch; reject(b);
        b=r; ++b.scratch.offset; reject(b);
        b=r; b.scratch.offset=544; reject(b);
        b=r; ++b.x.root.id; reject(b);
        b=r; ++b.scratch.root.owner; reject(b);
        b=r; b.y.offset=UINT64_MAX-31; reject(b);
        setenv("KUNLUN_RMS_NORM","1",1); reject(r); unsetenv("KUNLUN_RMS_NORM");
        setenv("KUNLUN_W8_PERROW","down",1); reject(r); unsetenv("KUNLUN_W8_PERROW");
        kunlun::wave_fault=2; reject(r); kunlun::wave_fault=0;
        assert(!cur.pending && !cur.next_layer);
    }
    void batch(unsigned m,unsigned mode) {
        if (cur.committed+m>capacity) assert(!api.truncate(ctx,&cur,1));
        const auto r=setup(m,mode);
        const auto before=cur;
        const auto count=cfg.layers;
        const unsigned n=mode==K2RT_STACK_NONE?0u:(mode==K2RT_STACK_LAST?1u:m);
        assert(!call(r));
        assert(made.started && made.committed && made.layers==count && made.projections==7*count);
        assert(made.residuals==2*count && made.norms==2*count && made.swiglu==count);
        assert(made.output_rows==n && made.final_norm==unsigned(n>0));
        assert(cur.committed==before.committed+m && cur.revision==before.revision+count+2);
        assert(!cur.pending && !cur.next_layer && plane_index==count);
        assert(glu_rows.size()==count && projected_rows.size()==7*count+1);
        for(unsigned i=0;i<count;++i) {
            const unsigned f=(mode==K2RT_STACK_LAST && i+1==count)?1u:m;
            assert(glu_rows[i]==f);
            for(unsigned j=0;j<7;++j) assert(projected_rows[1+7*i+j]==int(j<4?m:f));
        }
        const auto *dest=reinterpret_cast<const float*>(base+(2u<<20));
        for (unsigned i=0;i<n;++i) {
            float val=128.f+float(before.committed+m-n+i);
            for (unsigned a=0;a<count;++a) {
                val+=float(half_marker(4.f*(1+a)));
                const float g=2.f+a;
                val+=g/(1.f+std::exp(-g))*(2*g);
            }
            double sq=0;
            for (int j=0;j<2048;++j) sq+=double(val)*val;
            const float normalized=float(val/std::sqrt(sq/2048+268435456.f));
            for (unsigned j=0;j<2048;++j) assert(dest[i*2048+j]==normalized*(1.f+(j&1)));
        }
        for (unsigned j=n*2048;j<=m*2048;++j) assert(dest[j]==-5.f);
        auto stale=before;
        assert(table.run(ctx,&stale,&r,&made)==K2RT_OWNER && !made.started);
        assert(call(r)==K2RT_INVALID && !made.started);
    }
};

static void test_stack() {
    stack_observer=block_observer=observing=true;
    for (unsigned dim:{64u,128u}) for (unsigned layers:{1u,2u}) {
        Stack62 s(dim,layers);
        s.open_all();
        s.preflight();
        for (unsigned select:{0u,1u,2u}) {
            for (unsigned m:{17u,1u,64u,129u}) s.batch(m,select);
            assert(!s.api.truncate(s.ctx,&s.cur,17));
            s.batch(1,1);
        }
        s.finish_block();
    }
    for(unsigned f:{1u,8u,14u,15u,16u}) {
        Stack62 s(128,2);
        s.open_all();
        s.batch(17,2);
        auto r=s.setup(1,1);
        if (f<=14) fail_projection=f;
        else fault_ew=ew_calls+12+(f-14);
        int rc=s.call(r);
        assert(rc && s.made.started && !s.made.committed && !s.made.output_rows);
        assert(s.cur.committed==17 && s.made.layers==(f==1?0u:(f<=14?1u:2u)));
        assert(f<=14 || (s.cur.next_layer==2 && !s.made.final_norm));
        fail_projection=fault_ew=0;
        k2rt_kv_stats_v1 stats{};
        assert(!s.api.stats(s.ctx,&s.cur,&stats) && stats.first_error==rc && stats.committed_batches==1);
        assert(s.call(r)==K2RT_FAILED && !s.made.started);
        assert(s.api.commit(s.ctx,&s.cur)==K2RT_FAILED);
        s.finish_block(rc);
    }
    projected_rows.clear();
    stack_observer=block_observer=observing=false;
    std::puts("PASS Stack.run two bank parities, 60 appends, 76 preflight rejections and five sticky faults");
}
}
