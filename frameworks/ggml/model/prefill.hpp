// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "wide.hpp"
namespace gguf_frontend {
// Exclusive files keep large-vocabulary memory bounded by the current chunk.
// A partial prefix is deliberately retained on failure. It is never accepted.
class Output {
    int fd;
    B count=0;
public:
    explicit Output(const char *name):fd(::open(name,O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW|O_WRONLY,0600)){
        require(fd>=0,"new private output");
    }
    Output(const Output&)=delete;
    Output& operator=(const Output&)=delete;
    ~Output(){if(fd>=0)::close(fd);}
    void add(const Floats &values){
        auto *p=reinterpret_cast<const unsigned char*>(values.data());
        size_t n=values.size()*sizeof(float);
        while(n){
            const auto w=::write(fd,p,n);
            if(w<0 && errno==EINTR)continue;
            require(w>0,"archive write");
            p+=w;n-=size_t(w);count+=size_t(w);
        }
    }
    void finish(B bytes){
        struct stat st{};
        require(count==bytes && !::fstat(fd,&st) && S_ISREG(st.st_mode) && st.st_nlink==1 &&
                B(st.st_size)==bytes && !::fsync(fd),"archive extent or sync");
        const int rc=::close(fd);fd=-1;
        require(!rc,"archive close");
    }
};

// SPDX-License-Identifier: Apache-2.0
// The build credential is external. Link exactly the declared Dense edition.
#if defined(K2RT_WIDE_LONG) == defined(K2RT_WIDE_SHORT)
#error Select exactly one approved build edition
#endif
#ifdef K2RT_WIDE_LONG
constexpr const char *edition="long";
#elif !defined(K2RT_CORPUS)
constexpr const char *edition="short";
#endif
int wide(int argc,char **argv){
#ifdef K2RT_WIDE_LONG
    constexpr U cap=1024; // input bound only, Source resolves actual capacity
#else
    constexpr U cap=512;
#endif
#ifdef K2RT_CORPUS
    require(argc>=2,"--plan-corpus or --corpus");
#else
    require(argc>=2,"--plan-wide, --wide, --plan-full or --full");
#endif
    const std::string mode=argv[1];
#ifdef K2RT_CORPUS
    const bool inspect=mode=="--plan-corpus";
    require((inspect || mode=="--corpus") && argc==(inspect?4:7),
            "--plan-corpus or --corpus [BDF] MODEL IDS.i32 [SCORES HIDDEN]");
    const int i=inspect?2:3;
    constexpr U chunk=wide_model::wave;
#else
    const bool narrow_case=mode=="--plan-full" || mode=="--full";
    const bool inspect=mode=="--plan-wide" || mode=="--plan-full";
    require(inspect || mode=="--full" || mode=="--wide","mode");
    require(argc==(inspect?5:8)-int(narrow_case),"[BDF] [WIDTH] MODEL IDS.i32 [SCORES HIDDEN]");
    const int i=(inspect?3:4)-int(narrow_case);
    const U chunk=narrow_case?64u : ::number(argv[i-1],128,129);
#endif
    Api a;
    ggml_cpu_init();
    Source s(a,argv[i],0,chunk,argv[i+1],true,cap);
    const U tokens=U(s.input.st.st_size/4);
#ifdef K2RT_CORPUS
    const U blocks=wide_model::count_blocks(tokens);
    require(s.cfg.capacity==cap && s.vocab>=2,"corpus geometry");
#else
    require((narrow_case ? tokens==cap : wide_model::supported(tokens,s.m)) && s.vocab>=2,"wide actual inputs");
#endif
    for(U at=0;at<tokens;at+=s.m)(void)s.lookup(at,std::min(s.m,tokens-at));
    const auto describe=[&](){
#ifdef K2RT_CORPUS
        return std::string("{\"kind\":\"corpus\",\"edition\":\"short\",\"capacity\":512,\"prefix\":512,")
            +"\"selection\":0,\"dirty\":0,\"blocks\":"+std::to_string(blocks)+",\"source\":"+s.describe()+"}";
#else
        if(narrow_case)return std::string("{\"kind\":\"full75\",\"capacity\":512,\"prefix\":512,\"selection\":0,\"dirty\":0,\"source\":")+s.describe()+"}";
        return std::string("{\"kind\":\"wide76\",\"edition\":\"")+edition+
#ifdef K2RT_WIDE_LONG
            "\",\"capacity\":"+std::to_string(s.cfg.capacity)+",\"prefix\":"+std::to_string(tokens)+
#else
            "\",\"capacity\":512,\"prefix\":"+std::to_string(tokens)+
#endif
            ",\"selection\":0,\"dirty\":0,\"source\":"+s.describe()+"}";
#endif
    };
    const auto plan=describe();
    if(inspect){std::cout<<plan<<std::endl;return std::cout?0:3;}
    const auto bdf=pci(argv[2]);
    policy();
    expect_dso("GRAPH73_CPU_REALPATH");
#ifdef K2RT_CORPUS
    require(plan==value("CORPUS_PLAN"),"plan identity");
#else
    require(plan==value(narrow_case?"FULL75_PLAN":"WIDE76_PLAN"),"plan identity");
#endif
    const auto model=asserted_digest("GRAPH73_MODEL_SHA256");
    const auto input=asserted_digest("GRAPH73_INPUT_SHA256");
    B epoch=0;
    require(std::from_chars(model.data(),model.data()+16,epoch,16).ec==std::errc{} && epoch,"epoch");
    stack_model::Head head(s.raw(9*s.layers+2),s.roles.back().len,s.vocab,s.m);
    Output scores(argv[i+2]),hidden(argv[i+3]);
    BoundRun run_scope(a,s,bdf,epoch);
    auto &owner=run_scope.owner;
    auto &driver=run_scope.driver;
    const auto session=owner.cur.session;
    Meters meter(owner);
    U heads=0,emitted=0;
    std::ostringstream events;
    try{
#ifdef K2RT_CORPUS
        wide_model::corpus(driver,tokens,s.vocab,[&]{
            meter.truncate(0);
            events<<",[5,0,"<<owner.cur.revision<<"]";
            require(events.good(),"cut record");
        },
#else
        wide_model::evaluate(driver,tokens,s.m,s.vocab,
#endif
            [&](U at,U n){return s.lookup(at,n);},head,
            [&](const Floats &h,const Floats &z){
                hidden.add(h);scores.add(z);++heads;emitted+=U(z.size()/s.vocab);
            },
            [&](U at,U n,const k2rt_stack_io_report_v1 &r,U published){
                const auto &t=r.execution.base.progress;
                require(published==emitted && at+n==emitted && heads==meter.batches+1,"archived row count");
                if(at)events<<',';
#ifdef K2RT_CORPUS
                events<<"[0,"<<at%cap<<","<<at<<","<<n<<",0,"<<owner.cur.revision<<","
#else
                events<<"[0,"<<at<<","<<at<<","<<n<<",0,"<<owner.cur.revision<<","
#endif
                      <<r.upload_attempted<<","<<r.uploaded_bytes<<","<<t.started<<","<<t.committed
                      <<","<<t.output_rows<<","<<r.download_attempted<<","<<r.downloaded_bytes
                      <<","<<r.delivered<<","<<heads<<"]";
                meter.append(n);
            });
    }catch(...){
        const auto &r=driver.last();
        std::fprintf(stderr,"wide stopped batches=%llu last_upload=%u last_commit=%u last_delivery=%u cursor=%u\n",
            static_cast<unsigned long long>(meter.batches),r.upload_attempted,r.execution.base.progress.committed,
            r.delivered,owner.cur.committed);
        throw;
    }
    const B revision=owner.cur.revision;
#ifdef K2RT_CORPUS
    require(events.good() && owner.cur.committed==cap && meter.rows==tokens &&
            meter.batches==4*blocks && meter.tiles==meter.batches && meter.cuts==blocks-1 &&
            meter.discarded==tokens-cap && emitted==tokens && heads==meter.batches,"corpus ledger");
#else
    require(events.good() && owner.cur.committed==tokens && meter.rows==tokens &&
            meter.batches==(tokens+s.m-1)/s.m && !meter.cuts,"wide ledger");
#endif
    k2rt_kv_stats_v1 kv{};
    check(a.kv.stats(owner.ctx,&owner.cur,&kv),"final KV");
#ifdef K2RT_CORPUS
    require(kv.truncations==meter.cuts && kv.discarded_rows==meter.discarded &&
            kv.committed_batches==meter.batches && kv.appended_rows==tokens &&
            !kv.discarded_batches && !kv.first_error,"corpus close");
#endif
    owner.finish(meter.batches,meter.rows,meter.tiles);
    const auto &d=owner.dense;
    const auto &f=owner.flash;
    const auto &g=owner.guards;
    const B score_bytes=4*B(tokens)*s.vocab;
    scores.finish(score_bytes);
    hidden.finish(B(tokens)*row);
    require(describe()==plan,"source drift");
#ifdef K2RT_CORPUS
    std::cout<<"{\"v\":\"corpus\",\"model\":\""<<model<<"\",\"input\":\""<<input<<"\",\"plan\":"<<plan
#else
    std::cout<<"{\"v\":\""<<(narrow_case?"full75":"wide76")<<"\",\"model\":\""<<model<<"\",\"input\":\""<<input<<"\",\"plan\":"<<plan
#endif
             <<",\"batches\":"<<meter.batches<<",\"rows\":"<<meter.rows<<",\"heads\":"<<heads
             <<",\"emitted\":"<<emitted<<",\"truncations\":"<<meter.cuts
             <<",\"revision\":"<<revision<<",\"uploads\":"<<d.weight_uploads
             <<",\"submissions\":"<<d.submissions<<",\"flash\":"<<f.completed
             <<",\"binding\":["<<s.cfg.generation<<","<<session<<","<<epoch;
    for(U j=0;j<7*s.layers;++j)std::cout<<","<<owner.weight_generations[j];
    std::cout<<"],\"events\":["<<events.str()<<"],\"samples\":["<<meter.journal.str()
             <<"],\"hidden_bytes\":"<<B(tokens)*row<<",\"score_bytes\":"<<score_bytes<<",\"paths\":[";
    for(U j=0;j<8;++j){if(j)std::cout<<",";std::cout<<d.paths[j];}
    std::cout<<"],\"workspace\":["<<d.workspace_hbm<<","<<d.workspace_l3<<","<<f.workspace_hbm<<","<<f.workspace_l3
             <<"],\"arena\":["<<d.arena_live<<","<<d.arena_peak<<","<<d.arena_backings
             <<"],\"kv\":["<<kv.cold_bytes<<","<<kv.k_writes<<","<<kv.v_writes<<","<<kv.written_bytes<<","
             <<kv.completed_layers<<","<<kv.committed_batches<<","<<kv.appended_rows<<","<<kv.discarded_rows
#ifdef K2RT_CORPUS
             <<","<<kv.truncations
#endif
             <<"],\"roots\":["<<g.acquisitions<<","<<g.retirements<<","<<g.guard_checks<<","<<g.guard_failures
             <<","<<g.live_roots<<","<<g.arena_retired_bytes<<"],\"closed\":true}"<<std::endl;
    return std::cout?0:3;
}
} // namespace gguf_frontend
