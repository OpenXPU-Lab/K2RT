// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "hot_teacher.hpp"
#include <time.h>

namespace gguf_frontend {
static B nanoseconds() {
    struct timespec t{};
    require(!::clock_gettime(CLOCK_MONOTONIC_RAW,&t) && t.tv_sec>=0 && t.tv_nsec>=0 &&
            t.tv_nsec<1000000000L,"monotonic clock");
    return B(t.tv_sec)*1000000000ull+B(t.tv_nsec);
}

static int measure_cli(int argc,char **argv) {
    require(argc>=3 && !std::strcmp(argv[1],"measure"),"measure mode only");
    const bool inspect=!std::strcmp(argv[2],"--plan");
    require(inspect || !std::strcmp(argv[2],"--measure"),"measure or plan");
    require(argc==(inspect ? 7 : 10),"[BDF] MODEL IDS PREFIX REPEATS [SCORES HIDDEN]");
    const int i=inspect ? 3 : 4;
    const U prefix=number(argv[i+2],1,64),repeats=number(argv[i+3],1,32);
    Api a;
    ggml_cpu_init();
    Source s(a,argv[i],0,prefix,argv[i+1],true,256);
    require(s.input.st.st_size==4*(prefix+6),"prompt and six teachers");
    (void)s.lookup(0,prefix);
    for (U j=0;j<6;++j) (void)s.lookup(prefix+j,1);
    const auto describe=[&](){
        return std::string("{\"kind\":\"hot-teacher.v1\",\"repeats\":")+std::to_string(repeats)+
               ",\"prefix\":"+std::to_string(prefix)+",\"selection\":1,\"dirty\":0,\"source\":"+
               s.describe()+"}";
    };
    const auto plan=describe();
    if (inspect) {std::cout<<plan<<std::endl;return std::cout?0:3;}
    const auto bdf=pci(argv[3]);
    require(std::strcmp(argv[8],argv[9]),"output alias");
    for (int j=8;j<=9;++j) {
        struct stat st{};
        require(*argv[j] && ::lstat(argv[j],&st)<0 && errno==ENOENT,"new output");
    }
    policy();
    expect_dso("GRAPH73_CPU_REALPATH");
    require(plan==value("K2RT_MEASURE_PLAN"),"plan mismatch");
    const auto model=asserted_digest("GRAPH73_MODEL_SHA256");
    const auto input=asserted_digest("GRAPH73_INPUT_SHA256");
    B epoch=0;
    require(std::from_chars(model.data(),model.data()+16,epoch,16).ec==std::errc{} && epoch,"epoch");
    stack_model::Head head(s.raw(9*s.layers+2),s.roles.back().len,s.vocab,s.m);
    BoundRun active(a,s,bdf,epoch);
    auto &owner=active.owner;
    const B session=owner.cur.session;
    auto trial=stack_model::measure(active.driver,prefix,repeats,s.vocab,
        [&](U pos,U m){return s.lookup(pos,m);},head,nanoseconds);
    const B batches=B(repeats+1)*7,rows=B(repeats+1)*(prefix+6);
    const auto revision=owner.cur.revision;
    k2rt_kv_stats_v1 kv{};
    check(a.kv.stats(owner.ctx,&owner.cur,&kv),"terminal KV counters");
    require(kv.committed_batches==batches && kv.appended_rows==rows &&
            kv.truncations==repeats && kv.discarded_rows==rows-prefix-6 &&
            revision==1+(s.layers+2)*batches+repeats && trial.heads==batches,"trajectory");
    owner.finish(batches,rows,batches);
    const auto &d=owner.dense;
    const auto &f=owner.flash;
    const auto &g=owner.guards;
    for (auto v:d.paths) require(!v,"unexpected legacy bucket");
    require(describe()==plan,"file drift");
    save(argv[8],stack_model::TeacherPass::join(trial.last.scores));
    save(argv[9],stack_model::TeacherPass::join(trial.last.hidden));
    std::cout<<"{\"model\":\""<<model<<"\",\"input\":\""<<input<<"\",\"plan\":"<<plan
             <<",\"warmups\":1,\"batches\":"<<batches<<",\"rows\":"<<rows
             <<",\"heads\":"<<trial.heads<<",\"revision\":"<<revision
             <<",\"uploads\":"<<d.weight_uploads<<",\"submissions\":"<<d.submissions
             <<",\"flash\":"<<f.completed<<",\"binding\":["<<s.cfg.generation<<","<<session<<","<<epoch;
    for (U j=0;j<7*s.layers;++j) std::cout<<","<<owner.weight_generations[j];
    std::cout<<"],\"arena\":["<<d.arena_live<<","<<d.arena_peak<<","<<d.arena_backings
             <<"],\"paths\":[";
    for (U j=0;j<8;++j) {if (j) std::cout<<",";std::cout<<d.paths[j];}
    std::cout<<"],\"workspace\":["<<d.workspace_hbm<<","<<d.workspace_l3<<","<<f.workspace_hbm<<","<<f.workspace_l3
             <<"],\"dense_effects\":["<<d.weight_primary_bytes<<","<<d.weight_internal_representation_count
             <<","<<d.inputs<<","<<d.readbacks<<","<<d.arena_fences
             <<"],\"flash_effects\":["<<f.query_rows<<","<<f.common_slices<<","<<f.key_blocks
             <<","<<f.row_kernel_launches_expected<<"],\"kv\":["<<kv.cold_bytes<<","<<kv.k_writes<<","
             <<kv.v_writes<<","<<kv.written_bytes<<","<<kv.completed_layers<<","<<kv.committed_batches<<","
             <<kv.appended_rows<<","<<kv.truncations<<","<<kv.discarded_rows
             <<"],\"roots\":["<<g.acquisitions<<","<<g.retirements<<","<<g.guard_checks<<","<<g.guard_failures
             <<","<<g.live_roots<<","<<g.arena_retired_bytes<<"],\"pp_decode6_ns\":[";
    for (U j=0;j<repeats;++j) {
        if (j) std::cout<<",";
        std::cout<<"["<<trial.ns[j][0]<<","<<trial.ns[j][1]<<"]";
    }
    std::cout<<"],\"matched_warmup\":true,\"closed\":true}"<<std::endl;
    return std::cout?0:3;
}
} // namespace gguf_frontend

int main(int argc,char **argv) try {
    return gguf_frontend::measure_cli(argc,argv);
} catch (const std::exception &e) {
    std::cerr<<"teacher measurement rejected "<<e.what()<<std::endl;
    return 2;
} catch (...) { return 3; }
