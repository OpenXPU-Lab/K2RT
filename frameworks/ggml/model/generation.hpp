// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "feedback.hpp"
namespace gguf_frontend {
using stack_model::Ids;
void save_ids(const char *path,const Ids &ids){
    int fd=::open(path,O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW|O_WRONLY,0600);
    require(fd>=0,"ID output");
    const ssize_t size=ssize_t(ids.size()*sizeof(U));
    const ssize_t count=::write(fd,ids.data(),size);
    int synced=::fsync(fd),closed=::close(fd);
    require(count==size && !synced && !closed,"incomplete IDs");
}
void fresh(const char *path){
    struct stat s{};
    require(*path && ::lstat(path,&s)<0 && errno==ENOENT,"new output");
}

int generate(int argc,char **argv){
    constexpr U cap=256;
    require(argc>=2,"--plan or --decode");
    const bool plan_only=!std::strcmp(argv[1],"--plan");
    require(plan_only || !std::strcmp(argv[1],"--decode"),"mode");
    const int i=plan_only?2:3;
    require(argc==(plan_only?7:11),"MODEL PROMPT.i32 PREFIX LIMIT EOG.i32 [STEPS SCORES HIDDEN]");
    const U p=number(argv[i+2],1,cap),limit=number(argv[i+3],1,64);
    require(limit-1<=cap-p,"sequence capacity");
    Api a;
    ggml_cpu_init();
    Source s(a,argv[i],0,std::min(p,64u),argv[i+1],true,cap);
    require(s.input.st.st_size==4*p,"prompt count");
    File eog(argv[i+4],64*4);
    require(!(eog.st.st_size%4),"EOG length");
    Ids end(eog.st.st_size/4);
    std::memcpy(end.data(),eog.data,eog.st.st_size);
    stack_model::check_decode(p,limit,s.vocab,end);
    for(U j=0;j<p;j+=s.m)(void)s.lookup(j,std::min(s.m,p-j));
    const auto describe=[&](){
        return std::string("{\"prefix\":")+std::to_string(p)+",\"limit\":"+std::to_string(limit)+
               ",\"end\":"+eog.stamp()+",\"source\":"+s.describe()+"}";
    };
    const auto plan=describe();
    if(plan_only){std::cout<<plan<<std::endl;return std::cout?0:3;}
    const auto bdf=pci(argv[2]);
    std::set<std::string> paths;
    for(int j=i+5;j<i+8;++j){
        fresh(argv[j]);require(paths.insert(argv[j]).second,"output alias");
    }
    policy();
    expect_dso("GRAPH73_CPU_REALPATH");
    require(plan==value("GEN73_PLAN"),"plan mismatch");
    const auto model=asserted_digest("GRAPH73_MODEL_SHA256");
    const auto input=asserted_digest("GRAPH73_INPUT_SHA256");
    const auto stop=asserted_digest("GEN73_END_SHA256");
    B epoch=0;
    require(std::from_chars(model.data(),model.data()+16,epoch,16).ec==std::errc{} && epoch,"epoch");
    stack_model::Head head(s.raw(9*s.layers+2),s.roles.back().len,s.vocab,s.m);
    const auto *traits=ggml_get_type_traits(GGML_TYPE_Q4_0);
    require(traits && traits->to_float,"lookup");
    auto embed=[&](U token){
        require(token<s.vocab,"choice");
        Floats x(width);
        traits->to_float(s.raw(9*s.layers+1)+B(token)*1152,x.data(),width);
        fits_half(x.data(),width);
        return x;
    };
    BoundRun run_scope(a,s,bdf,epoch);
    auto &owner=run_scope.owner;
    auto &driver=run_scope.driver;
    const auto session=owner.cur.session;
    std::ostringstream events;
    auto observe=[&](U at,U m,U pick,const k2rt_stack_io_report_v1 &r,U decisions){
        const auto &u=r.execution.base.progress;
        if(at)events<<',';
        events<<"["<<at<<","<<m<<","<<pick<<","<<owner.cur.revision<<","
              <<r.upload_attempted<<","<<r.uploaded_bytes<<","<<u.started<<","<<u.committed
              <<","<<u.output_rows<<","<<r.download_attempted<<","<<r.downloaded_bytes
              <<","<<r.delivered<<","<<decisions<<"]";
    };
    stack_model::Generation result;
    try{
        result=stack_model::generate(driver,p,limit,s.vocab,end,
            [&](U pos,U m){return s.lookup(pos,m);},embed,head,observe);
    }catch(...){
        const auto &z=driver.last();
        std::fprintf(stderr,"generation stopped upload=%u committed=%u delivered=%u cursor=%u\n",
            z.upload_attempted,z.execution.base.progress.committed,z.delivered,owner.cur.committed);
        throw;
    }
    const auto rows=owner.cur.committed;
    const auto revision=owner.cur.revision;
    const auto count=result.ids.size();
    require(count && count<=limit && result.hidden.size()==count*width && result.trace.size()==4*count &&
            result.scores.size()==count*s.vocab && rows==p+count-1,"output extent");
    k2rt_kv_stats_v1 kv{};
    check(a.kv.stats(owner.ctx,&owner.cur,&kv),"final KV ledger");
    owner.finish(result.batches,rows,result.batches);
    const auto &d=owner.dense;
    const auto &f=owner.flash;
    const auto &g=owner.guards;
    require(describe()==plan,"file drift");
    save(argv[i+6],result.scores);
    save(argv[i+7],result.hidden);
    save_ids(argv[i+5],result.trace);
    std::cout<<"{\"v\":\"generate73\",\"model\":\""<<model<<"\",\"input\":\""<<input
             <<"\",\"end\":\""<<stop<<"\",\"plan\":"<<plan
             <<",\"decisions\":"<<count<<",\"content\":"<<count-U(result.eog)
             <<",\"eog\":"<<U(result.eog)<<",\"kv_rows\":"<<rows<<",\"revision\":"<<revision
             <<",\"batches\":"<<result.batches<<",\"uploads\":"<<d.weight_uploads
             <<",\"submissions\":"<<d.submissions<<",\"flash\":"<<f.completed
             <<",\"binding\":["<<s.cfg.generation<<","<<session<<","<<epoch;
    for(U j=0;j<7*s.layers;++j)std::cout<<","<<owner.weight_generations[j];
    std::cout<<"],\"events\":["<<events.str()<<"],\"paths\":[";
    for(U j=0;j<8;++j){if(j)std::cout<<",";std::cout<<d.paths[j];}
    std::cout<<"],\"arena\":["<<d.arena_live<<","<<d.arena_peak<<","<<d.arena_backings
             <<"],\"workspace\":["<<d.workspace_hbm<<","<<d.workspace_l3<<","<<f.workspace_hbm<<","<<f.workspace_l3
             <<"],\"kv\":["<<kv.cold_bytes<<","<<kv.k_writes<<","<<kv.v_writes<<","<<kv.written_bytes
             <<","<<kv.completed_layers<<","<<kv.committed_batches<<","<<kv.appended_rows<<","<<kv.discarded_rows
             <<"],\"roots\":["<<g.acquisitions<<","<<g.retirements<<","<<g.guard_checks<<","<<g.guard_failures
             <<","<<g.live_roots<<","<<g.arena_retired_bytes<<"],\"closed\":true}"<<std::endl;
    return std::cout?0:3;
}

int feedback(int argc,char **argv){
    constexpr U cap=256;
    require(argc>=2,"--plan-feedback or --feedback");
    const bool plan_only=!std::strcmp(argv[1],"--plan-feedback");
    require(plan_only || !std::strcmp(argv[1],"--feedback"),"mode");
    const int i=plan_only?2:3;
    require(argc==(plan_only?7:14),"MODEL PROMPT.i32 PREFIX LIMIT EOG.i32 [STEPS SCORES HIDDEN FIXED_STEPS FIXED_SCORES FIXED_HIDDEN]");
    const U p=number(argv[i+2],1,cap),limit=number(argv[i+3],1,64);
    require(limit-1<=cap-p,"sequence capacity");
    Api a;
    ggml_cpu_init();
    Source s(a,argv[i],0,std::min(p,64u),argv[i+1],true,cap);
    require(s.input.st.st_size==4*p,"prompt count");
    File eog(argv[i+4],64*4);
    require(!(eog.st.st_size%4),"EOG length");
    Ids end(eog.st.st_size/4);
    std::memcpy(end.data(),eog.data,eog.st.st_size);
    stack_model::check_decode(p,limit,s.vocab,end);
    for(U j=0;j<p;j+=s.m)(void)s.lookup(j,std::min(s.m,p-j));
    const auto describe=[&](){
        return std::string("{\"kind\":\"feedback73\",\"prefix\":")+std::to_string(p)+",\"limit\":"+std::to_string(limit)+
               ",\"end\":"+eog.stamp()+",\"source\":"+s.describe()+"}";
    };
    const auto plan=describe();
    if(plan_only){std::cout<<plan<<std::endl;return std::cout?0:3;}
    const auto bdf=pci(argv[2]);
    std::set<std::string> paths;
    for(int j=i+5;j<i+11;++j){
        fresh(argv[j]);require(paths.insert(argv[j]).second,"output alias");
    }
    policy();
    expect_dso("GRAPH73_CPU_REALPATH");
    require(plan==value("GEN73_FEEDBACK_PLAN"),"plan mismatch");
    const auto model=asserted_digest("GRAPH73_MODEL_SHA256");
    const auto input=asserted_digest("GRAPH73_INPUT_SHA256");
    const auto stop=asserted_digest("GEN73_END_SHA256");
    B epoch=0;
    require(std::from_chars(model.data(),model.data()+16,epoch,16).ec==std::errc{} && epoch,"epoch");
    stack_model::Head head(s.raw(9*s.layers+2),s.roles.back().len,s.vocab,s.m);
    const auto *traits=ggml_get_type_traits(GGML_TYPE_Q4_0);
    require(traits && traits->to_float,"lookup");
    auto embed=[&](U token){
        require(token<s.vocab,"choice");
        Floats x(width);
        traits->to_float(s.raw(9*s.layers+1)+B(token)*1152,x.data(),width);
        fits_half(x.data(),width);
        return x;
    };
    BoundRun run_scope(a,s,bdf,epoch);
    auto &owner=run_scope.owner;
    auto &driver=run_scope.driver;
    const auto session=owner.cur.session;
Meters meter(owner);
    std::ostringstream events;
    auto observe=[&](U stage,U at,U m,U pick,const k2rt_stack_io_report_v1 &r,U decisions){
        const auto &u=r.execution.base.progress;
        if(meter.batches)events<<',';
        events<<"["<<stage<<","<<at<<","<<m<<","<<pick<<","<<owner.cur.revision<<","
              <<r.upload_attempted<<","<<r.uploaded_bytes<<","<<u.started<<","<<u.committed
              <<","<<u.output_rows<<","<<r.download_attempted<<","<<r.downloaded_bytes
              <<","<<r.delivered<<","<<decisions<<"]";
        meter.append(m);
    };
    auto cut=[&](U stage,U keep){
        events<<",[5,"<<stage<<","<<keep<<","<<owner.cur.revision<<"]";
        meter.truncate(keep);
    };
    stack_model::Feedback result;
    try{
        result=stack_model::feedback(driver,p,limit,s.vocab,end,
             [&](U pos,U m){return s.lookup(pos,m);},embed,head,observe,cut);
    }catch(...){
        const auto &z=driver.last();
        std::fprintf(stderr,"feedback stopped batches=%llu cuts=%llu last_upload=%u last_commit=%u last_delivery=%u cursor=%u\n",
            static_cast<unsigned long long>(meter.batches),static_cast<unsigned long long>(meter.cuts),
            z.upload_attempted,z.execution.base.progress.committed,z.delivered,owner.cur.committed);
        throw;
    }
    const auto &g=result.natural;
    const auto n=g.ids.size();
    const auto final_rows=owner.cur.committed;
    const auto revision=owner.cur.revision;
    require(n && n<=limit && final_rows==p+n-1 && g.trace.size()==4*n &&
            g.hidden.size()==n*width && g.scores.size()==n*s.vocab &&
            meter.rows==2*p+3*(n-1) && meter.cuts==1+U(n>1) && meter.batches==result.batches &&
            events.good(),"final counts");
    owner.finish(meter.batches,meter.rows,meter.tiles);
    require(describe()==plan,"binding drift");
    save_ids(argv[i+5],g.trace);
    save(argv[i+6],g.scores);
    save(argv[i+7],g.hidden);
    save_ids(argv[i+8],result.trace);
    save(argv[i+9],result.scores);
    save(argv[i+10],result.hidden);
    const auto &d=owner.dense;
    const auto &b=owner.guards;
    std::cout<<"{\"v\":\"feedback73\",\"model\":\""<<model<<"\",\"input\":\""<<input
             <<"\",\"end\":\""<<stop<<"\",\"plan\":"<<plan
             <<",\"decisions\":"<<n<<",\"content\":"<<n-U(g.eog)<<",\"eog\":"<<U(g.eog)
             <<",\"kv_rows\":"<<final_rows<<",\"revision\":"<<revision
             <<",\"batches\":"<<meter.batches<<",\"rows\":"<<meter.rows<<",\"heads\":"<<3*n-1
             <<",\"different_rows\":"<<result.different<<",\"uploads\":"<<d.weight_uploads
             <<",\"submissions\":"<<d.submissions<<",\"flash\":"<<owner.flash.completed
             <<",\"binding\":["<<s.cfg.generation<<","<<session<<","<<epoch;
    for(U j=0;j<7*s.layers;++j)std::cout<<","<<owner.weight_generations[j];
    std::cout<<"],\"events\":["<<events.str()<<"],\"samples\":["<<meter.journal.str()
             <<"],\"arena\":["<<d.arena_live<<","<<d.arena_peak<<","<<d.arena_backings
             <<"],\"roots\":["<<b.acquisitions<<","<<b.retirements<<","<<b.guard_checks
             <<","<<b.guard_failures<<","<<b.live_roots<<","<<b.arena_retired_bytes
             <<"],\"closed\":true}"<<std::endl;
    if(!std::cout)return 3;
    return result.different?4:0;
}
} // namespace gguf_frontend
