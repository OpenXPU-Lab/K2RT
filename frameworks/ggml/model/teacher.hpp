// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <optional>
namespace gguf_frontend {
int run(int argc,char **argv){
    require(argc>=2,"missing graph mode");
    const std::string mode=argv[1];
    const bool trace=mode=="--trace512" || mode=="--plan-trace512";
    const bool large=trace || mode=="--audit512" || mode=="--plan512";
    const bool inspect=mode=="--plan" || mode=="--plan512" || mode=="--plan-trace512";
    const bool audit=mode=="--audit" || mode=="--audit512" || mode=="--trace512";
    require(inspect || audit || mode=="--check","mode");
    const U cap=large?512:256;
    const int i=inspect?2:3;
    require(argc==(inspect?7:(audit?10:9)),"MODEL IDS.i32 PREFIX SELECT DIRTY");
    const U prefix=number(argv[i+2],1,cap-6);
    const U selection=number(argv[i+3],0,!trace && (inspect || audit)?stack_model::full_last:2u);
    const bool full=selection==stack_model::full_last;
    const bool dirty=number(argv[i+4],0,1)!=0;
    Api a;
    ggml_cpu_init();
    Source s(a,argv[i],0,std::min(prefix,64u),argv[i+1],true,cap);
    const U tokens=U(s.input.st.st_size/4);
    require(tokens==prefix+(dirty?12:6),"teacher token span");
    if(dirty){
        bool changed=false;
        for(U j=0;j<6;++j)changed|=s.token(prefix+j)!=s.token(prefix+6+j);
        require(changed,"identical dirty tail");
    }
    // Validate every selected embedding before opening any device root.
    for(U j=0;j<tokens;j+=s.m)(void)s.lookup(j,std::min(s.m,tokens-j));
    const auto plan=std::string(trace?"{\"meter\":1,\"capacity\":512,":large?"{\"capacity\":512,":"{")+
        "\"prefix\":"+std::to_string(prefix)+",\"selection\":"+
        std::to_string(selection)+",\"dirty\":"+std::to_string(dirty)+",\"source\":"+s.describe()+"}";
    if(inspect){std::cout<<plan<<std::endl;return std::cout?0:3;}
    const auto bdf=pci(argv[2]);
    const char *dst=argv[i+5];
    struct stat st{};
    require(*dst && ::lstat(dst,&st)<0 && errno==ENOENT,"new logits");
    const char *hd=audit?argv[i+6]:nullptr;
    if(audit)require(*hd && std::strcmp(dst,hd) && ::lstat(hd,&st)<0 && errno==ENOENT,"new hidden");
    policy();
    expect_dso("GRAPH73_CPU_REALPATH");
    require(plan==value(trace?"GRAPH73_TRACE512":large?"GRAPH73_PLAN512":"GRAPH73_PLAN"),"plan mismatch");
    const auto model=asserted_digest("GRAPH73_MODEL_SHA256");
    const auto input=asserted_digest("GRAPH73_INPUT_SHA256");
    B epoch=0;
    require(std::from_chars(model.data(),model.data()+16,epoch,16).ec==std::errc{} && epoch,"epoch");
    stack_model::Head head(s.raw(9*s.layers+2),s.roles.back().len,s.vocab,s.m);
    const U emitted=(dirty?24:12)+(selection==0?prefix:U(selection!=K2RT_STACK_NONE));
    Floats output;output.reserve(B(emitted)*s.vocab);
    Floats hidden;
    if(audit)hidden.reserve(B(emitted)*width);
    Floats teacher(B(6)*s.vocab);
    BoundRun run_scope(a,s,bdf,epoch);
    auto &owner=run_scope.owner;
    auto &driver=run_scope.driver;
    const auto session=owner.cur.session;
    std::optional<Meters> meter;
    if(trace)meter.emplace(owner);
    B batches=0,rows=0,heads=0,cuts=0;
    std::ostringstream events,widths;
    try {
        stack_model::walk(prefix,s.m,cap,selection,dirty,tokens,
        [&](stack_model::Stage stage,U at,U src,U m,U pick){
            const auto x=s.lookup(src,m);
            U consumed=0;
            auto score_rows=[&](U first,U n,const Floats &h){
                if(full)require(first==at+m-1 && n==1,"final row");
                if(audit)hidden.insert(hidden.end(),h.begin(),h.end());
                auto logits=head(h,n);
                if(stage!=stack_model::Stage::prefill){
                    require(first==at && n==1 && first>=prefix && first<prefix+6,"teacher row");
                    auto *ref=teacher.data()+B(first-prefix)*s.vocab;
                    if(stage==stack_model::Stage::teacher)std::memcpy(ref,logits.data(),4*s.vocab);
                    else if(stage!=stack_model::Stage::dirty)
                        require(!std::memcmp(ref,logits.data(),4*s.vocab),"nonidentical replay");
                }
                ++heads;consumed=n;output.insert(output.end(),logits.begin(),logits.end());
            };
            driver.append(at,m,pick,x,[&](U first,U n,const Floats &h){
                stack_model::deliver_head(selection,stage,first,n,h,score_rows);
            });
            const auto &r=driver.last();
            const auto &u=r.execution.base.progress;
            if(full){
                if(batches)widths<<',';
                widths<<"["<<u.output_rows<<","<<consumed<<"]";
                require(widths.good(),"width record");
            }
            if(batches)events<<',';
            events<<"["<<U(stage)<<","<<at<<","<<src<<","<<m<<","<<pick
                  <<","<<owner.cur.revision<<","<<r.upload_attempted<<","<<r.uploaded_bytes
                  <<","<<u.started<<","<<u.committed<<","<<u.output_rows<<","<<r.download_attempted
                  <<","<<r.downloaded_bytes<<","<<r.delivered<<","<<heads<<"]";
            rows+=m;++batches;
            if(meter)meter->append(m);
        },[&](U keep){
            driver.truncate(keep);
            if(meter)meter->truncate(keep);
            if(audit)events<<",[5,"<<owner.cur.committed<<","<<owner.cur.revision<<"]";
            ++cuts;
        });
    } catch(...){
        const auto &z=driver.last();
        std::fprintf(stderr,"graph73 stop upload=%u committed=%u delivered=%u cursor=%u\n",
            z.upload_attempted,z.execution.base.progress.committed,z.delivered,owner.cur.committed);
        throw;
    }
    require(output.size()==B(emitted)*s.vocab && owner.cur.committed==prefix+6,"emission");
    const B final_revision=owner.cur.revision;
    k2rt_kv_stats_v1 kv{};
    check(a.kv.stats(owner.ctx,&owner.cur,&kv),"final KV ledger");
    if(meter)require(meter->rows==rows && meter->batches==batches && meter->cuts==cuts,"sample count");
    owner.finish(batches,rows,batches);
    const auto &d=owner.dense;
    const auto &f=owner.flash;
    const auto &g=owner.guards;
    std::ostringstream record;
    if(audit){
        require(hidden.size()==B(emitted)*width,"hidden extent");
        record<<",\"binding\":["<<s.cfg.generation<<","<<session<<","<<epoch;
        for(U j=0;j<7*s.layers;++j)record<<","<<owner.weight_generations[j];
        record<<"],\"hidden_bytes\":"<<hidden.size()*sizeof(float)
              <<",\"dense_effects\":["<<d.weight_primary_bytes<<","<<d.weight_internal_representation_count
              <<","<<d.inputs<<","<<d.readbacks<<","<<d.arena_fences
              <<"],\"flash_effects\":["<<f.query_rows<<","<<f.common_slices<<","<<f.key_blocks
              <<","<<f.row_kernel_launches_expected<<"]";
    }
    if(meter)record<<",\"samples\":["<<meter->journal.str()<<"]";
    if(full)record<<",\"widths\":["<<widths.str()<<"]";
    record<<",\"events\":["<<events.str()<<"],\"paths\":[";
    for(U j=0;j<8;++j){if(j)record<<",";record<<d.paths[j];}
    record<<"],\"workspace\":["<<d.workspace_hbm<<","<<d.workspace_l3<<","<<f.workspace_hbm<<","<<f.workspace_l3
          <<"],\"arena\":["<<d.arena_live<<","<<d.arena_peak<<","<<d.arena_backings
          <<"],\"kv\":["<<kv.cold_bytes<<","<<kv.k_writes<<","<<kv.v_writes<<","<<kv.written_bytes<<","
          <<kv.completed_layers<<","<<kv.committed_batches<<","<<kv.appended_rows<<","<<kv.discarded_rows
          <<"],\"roots\":["<<g.acquisitions<<","<<g.retirements<<","<<g.guard_checks<<","<<g.guard_failures
          <<","<<g.live_roots<<","<<g.arena_retired_bytes<<"]";
    require(plan.find(s.describe())!=std::string::npos,"file drift");
    save(dst,output);
    if(audit)save(hd,hidden);
    std::cout<<"{\"v\":73,\"model\":\""<<model<<"\",\"input\":\""<<input<<"\",\"plan\":"<<plan
             <<",\"batches\":"<<batches<<",\"rows\":"<<rows<<",\"heads\":"<<heads
             <<",\"emitted\":"<<emitted<<",\"truncations\":"<<cuts<<",\"revision\":"<<final_revision
             <<",\"uploads\":"<<owner.dense.weight_uploads<<",\"submissions\":"<<owner.dense.submissions
             <<",\"flash\":"<<owner.flash.completed<<record.str()<<",\"closed\":true}"<<std::endl;
    return std::cout?0:3;
}
} // namespace gguf_frontend
