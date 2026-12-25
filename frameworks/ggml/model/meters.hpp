// SPDX-License-Identifier: Apache-2.0
#pragma once
// Sample only the current session.
// Keep the original binding snapshots. Do not call loaded again.
namespace gguf_frontend {
struct Meters {
    Owner &o;
    const B generation,session,epoch;
    const std::array<B,7*64> original;
    const std::array<Root,3> leases;
    B tiles=0,batches=0,rows=0,cuts=0,discarded=0;
#ifdef K2RT_WIDE_LONG
    B blocks=0;
#endif
    std::ostringstream journal;
    explicit Meters(Owner &v):o(v),generation(v.cur.generation),session(v.cur.session),
        epoch(v.src.cfg.model_epoch),original(v.weight_generations),
        leases{v.roots[0],v.roots[1],v.roots[2]} {sample();}

    void sample(){
        auto &a=o.a;
        const auto &src=o.src;
        const B layers=src.layers,done=layers*batches;
        const auto &c=o.cur;
        require(c.generation==generation && src.cfg.generation==generation && c.session==session &&
                epoch==src.cfg.model_epoch && !c.pending && !c.next_layer && !c.reserved &&
                c.revision==1+(layers+2)*batches+cuts && c.committed==rows-discarded,"sample cursor");
        for(U i=0;i<3;++i)
            require(o.roots[i].id==leases[i].id && o.roots[i].owner==leases[i].owner,"root changed");
        for(U j=0;j<layers;++j){
            const auto &b=src.blocks[j];
            const Binding *ws[]={&b.attention.weight[0],&b.attention.weight[1],&b.attention.weight[2],
                                 &b.o,&b.gate,&b.up,&b.down};
            for(U i=0;i<7;++i){
                const U k=7*j+i;
                require(original[k] && o.loaded[k] && ws[i]->owned==o.loaded[k] &&
                        ws[i]->generation==original[k] && o.weight_generations[k]==original[k],"weight changed");
            }
        }
        k2rt_dense_stats_v1 d{};
        k2rt_flash_stats_v1 f{};
        k2rt_kv_stats_v1 k{};
        check(a.d.base.base.stats(o.ctx,&d),"Dense snapshot");
        check(a.f.stats(o.ctx,src.cfg.common_runtime,generation,&f),"Flash snapshot");
        check(a.kv.stats(o.ctx,&o.cur,&k),"KV snapshot");
        require(!d.failed && !d.last_sdk && d.weights==7*layers && d.weight_uploads==d.weights &&
                !d.weight_internal_representation_count && d.weight_primary_bytes==src.packed &&
                !d.inputs && !d.readbacks && d.arena_live==src.reserved && d.arena_bytes==src.arena &&
                d.arena_peak>=d.arena_live && d.arena_peak<=d.arena_bytes && d.arena_backings==1 &&
                d.submissions==7*done,"Dense drift");
        require(!f.failed && !f.first_error && f.attempted==done && f.completed==done &&
#ifdef K2RT_WIDE_LONG
                f.common_slices==tiles*layers && f.key_blocks==blocks*layers &&
                f.row_kernel_launches_expected==(4*tiles+3*blocks)*layers &&
#else
                f.common_slices==tiles*layers && f.key_blocks==tiles*layers && f.row_kernel_launches_expected==7*tiles*layers &&
#endif
                f.query_rows==rows*layers,"Flash drift");
        require(!k.first_error && !k.discarded_batches && k.cold_bytes==src.plan.private_bytes &&
                k.k_writes==done && k.v_writes==done && k.written_bytes==1024*layers*rows &&
                k.completed_layers==done && k.committed_batches==batches && k.appended_rows==rows &&
                k.truncations==cuts && k.discarded_rows==discarded,"KV drift");
        if(batches||cuts)journal<<',';
        journal<<"[["<<c.generation<<","<<c.session<<","<<c.revision<<","<<c.committed<<"],["
          <<d.weight_uploads<<","<<d.weights<<","<<d.weight_primary_bytes<<","<<d.weight_internal_representation_count
          <<","<<d.submissions<<","<<d.inputs<<","<<d.readbacks<<","<<d.arena_fences<<"],["
          <<f.attempted<<","<<f.completed<<","<<f.common_slices<<","<<f.key_blocks<<","<<f.query_rows
          <<","<<f.row_kernel_launches_expected<<"],["<<k.k_writes<<","<<k.v_writes<<","<<k.written_bytes
          <<","<<k.completed_layers<<","<<k.committed_batches<<","<<k.appended_rows<<","<<k.truncations
          <<","<<k.discarded_rows<<"],["<<d.workspace_hbm<<","<<d.workspace_l3<<","<<f.workspace_hbm
          <<","<<f.workspace_l3<<"],[";
        for(U i=0;i<8;++i){if(i)journal<<",";journal<<d.paths[i];}
        journal<<"]]";
        require(bool(journal),"sample recording");
    }
#ifdef K2RT_WIDE_LONG
    void append(U m){
        const B slices=(m+127)/128;
        blocks+=slices*((rows-discarded+m+511)/512);
        tiles+=slices;rows+=m;++batches;sample();
    }
#else
    void append(U m){tiles+=(m+127)/128;rows+=m;++batches;sample();}
#endif
    void truncate(U keep){
        require(keep<rows-discarded,"sample truncate");
        discarded=rows-keep;++cuts;sample();
    }
};
} // namespace gguf_frontend
