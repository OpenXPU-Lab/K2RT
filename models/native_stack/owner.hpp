// SPDX-License-Identifier: Apache-2.0
#pragma once
// Included after binding.hpp in a single translation unit.
namespace gguf_frontend {
template<class Api,class Source>
struct StackOwner {
    Api &a;
    Source &src;
    k2rt_dense_q4 *ctx=nullptr;
    k2rt_dense_weight *loaded[7*64]{};
    std::array<B,7*64> weight_generations{};
    Root roots[3]{};
    Span spans[3]{};
    k2rt_kv_cursor_v1 cur{};

    k2rt_dense_stats_v1 dense{};
    k2rt_flash_stats_v1 flash{};

    k2rt_dense_root_stats_v1 guards{};
    bool closing=false;

    StackOwner(Api &api,Source &s):a(api),src(s) {}
    StackOwner(const StackOwner&)=delete;
    ~StackOwner() {
        if(!ctx || closing) return;
        if(a.d.root_fence(ctx)!=K2RT_OK) {std::fputs("cleanup fence failed\n",stderr);return;}
        if(cur.session && a.kv.close(ctx,&cur)!=K2RT_OK) {std::fputs("cleanup session failed\n",stderr);return;}
        for(auto &r:roots) if(r.id && a.d.root_retire(ctx,&r)!=K2RT_OK) {
            std::fputs("cleanup root failed\n",stderr);return;
        }
        std::fprintf(stderr,"cleanup close status=%d\n",int(a.d.base.base.close(&ctx)));
    }
    void acquire(U i,B bytes) {
        check(a.d.root_acquire(ctx,bytes,0,&roots[i]),"acquire");
        check(a.d.root_view(ctx,&roots[i],0,bytes,&spans[i]),"view");
        auto v=spans[i];
        require(v.base && !(v.base%256) && v.bytes==bytes && !v.offset && !v.pd && !v.reserved &&
                v.base<=UINTPTR_MAX-bytes && !((v.base^(v.base+bytes-1))>>32),"root range");
        for(U j=0;j<i;++j)
            require(v.base+bytes<=spans[j].base || spans[j].base+spans[j].bytes<=v.base,"root collision");
    }
    void start(B bdf,B epoch) {
        const k2rt_dense_config_v1 cfg{0,K2RT_DENSE_Q4_GUARDS,bdf,0,src.arena,0,0};
        check(a.d.base.open_device(&cfg,&ctx),"open_device");
        auto &s=src;
        s.cfg.model_epoch=epoch;
        check(a.f.context(ctx,s.cfg.common_runtime,&s.cfg.generation),"Flash context");
        require(s.cfg.generation && epoch,"binding");
        acquire(0,s.m*row);
        require(::lease_bounds::covers(spans[0].base,spans[0].bytes,cfg.arena_bytes),"guarded arena range");
        std::set<B> generations;
        for(U j=0;j<s.layers;++j){auto &b=s.blocks[j];
        Binding *dst[]={&b.attention.weight[0],&b.attention.weight[1],&b.attention.weight[2],
                        &b.o,&b.gate,&b.up,&b.down};
        for(U i=0;i<7;++i) {
            const auto &t=s.roles[9*j+i];
            const k2rt_dense_shape_v1 shape{t.k,t.n,t.name.c_str()};
            check(a.d.base.base.load(ctx,&shape,s.raw(9*j+i),t.len,&loaded[7*j+i]),"Q4 load");
            check(a.g.loaded(ctx,loaded[7*j+i],dst[i]),"bind");
            require(loaded[7*j+i] && dst[i]->owned==loaded[7*j+i] && dst[i]->generation &&
                    generations.insert(dst[i]->generation).second,"weight generation");
            weight_generations[7*j+i]=dst[i]->generation;
        }
        }
        acquire(1,s.plan.scratch_bytes);acquire(2,s.m*row);
        {
            check(a.s.base.base.base.open(ctx,&s.cfg,s.blocks.data(),s.layers,&s.last,&cur),"stack open");
            require(cur.generation==s.cfg.generation && cur.session && cur.revision==1 &&
                    !cur.pending && !cur.committed && !cur.next_layer,"cursor at entry");
        }
        check(a.d.base.base.stats(ctx,&dense),"resident");
        require(!dense.failed && !dense.last_sdk && !dense.submissions && dense.weight_uploads==7*src.layers &&
                dense.weights==7*src.layers && dense.weight_primary_bytes==s.packed &&
                dense.arena_bytes==src.arena && dense.arena_live==s.reserved,"resident accounting");
    }
    void finish(B batches,B rows,B tiles) {
        require(batches && tiles>=batches && tiles<=2*batches,"invalid query tile total");
#ifdef K2RT_WIDE_LONG
        // Reconstruct the complete ALL trajectory independently at drain.
        require(rows && rows<=src.cfg.capacity && src.m &&
                batches==(rows+src.m-1)/src.m && rows==B(src.input.st.st_size)/4,"wide drain");
        B slices=0,blocks=0;
        for(B pos=0;pos<rows;pos+=src.m){
            const B end=std::min(rows,pos+src.m);
            const B count=(end-pos+127)/128;
            slices+=count;
            blocks+=count*((end+511)/512);
        }
        require(tiles==slices,"wide query slices");
#endif
        // Driver and Head checked every published row before accumulation.
        check(a.f.stats(ctx,src.cfg.common_runtime,src.cfg.generation,&flash),"flash stats");
        check(a.d.base.base.stats(ctx,&dense),"dense stats");
        require(!dense.failed && !dense.last_sdk && dense.submissions==7*src.layers*batches && dense.weight_uploads==7*src.layers &&
                dense.weights==7*src.layers && dense.arena_live==src.reserved && dense.weight_primary_bytes==src.packed &&
                flash.attempted==src.layers*batches && flash.completed==flash.attempted && !flash.failed && !flash.first_error &&
#ifdef K2RT_WIDE_LONG
                flash.common_slices==tiles*src.layers && flash.key_blocks==blocks*src.layers && flash.query_rows==rows*src.layers &&
                flash.row_kernel_launches_expected==(4*tiles+3*blocks)*src.layers,"component counters");
#else
                flash.common_slices==tiles*src.layers && flash.key_blocks==tiles*src.layers && flash.query_rows==rows*src.layers &&
                flash.row_kernel_launches_expected==7*tiles*src.layers,"component counters");
#endif
        closing=true;
        if(cur.session) check(a.kv.close(ctx,&cur),"close session");
        require(!cur.session,"retained session");
        for(auto &r:roots) if(r.id){
            check(a.d.root_check(ctx,&r),"check guards");
            check(a.d.root_retire(ctx,&r),"retire");
            require(!r.id,"retained root");
        }
        check(a.d.root_fence(ctx),"root fence");
        for(auto &p:loaded) if(p) check(a.d.base.base.unload(ctx,&p),"unload");
        check(a.d.root_fence(ctx),"unload fence");
        check(a.d.root_stats(ctx,&guards),"root stats");
        require(guards.acquisitions==4 && guards.retirements==4 && guards.guard_checks==7 &&
                !guards.guard_failures && !guards.live_roots && !guards.logical_live_bytes &&
                !guards.reserved_live_bytes && !guards.arena_retired_bytes && !guards.arena_pressure_fences &&
                !guards.retained_unpublished_bytes && !guards.first_error && !guards.last_sdk,"root drain");
        k2rt_dense_stats_v1 end{};
        check(a.d.base.base.stats(ctx,&end),"final stats");
        require(!end.weights && !end.weight_primary_bytes && !end.arena_live && !end.failed &&
                !end.last_sdk && end.submissions==7*src.layers*batches,"final arena");
        check(a.d.base.base.close(&ctx),"close");
        require(!ctx,"retained owner");
    }
};
} // namespace gguf_frontend
