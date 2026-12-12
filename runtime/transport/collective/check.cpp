#include "k2rt_collective.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {
using ID=k2rt_tensor;
using Stats=k2rt_tensor_stats_v1;
using Receipt=k2rt_collective_receipt_v1;
using Data=std::vector<float>;
k2rt_tensor_api_v1 a{};
k2rt_collective_api_v1 c{};
k2rt_tensor_context *ctx=nullptr;
#define REQUIRE(expr) do { if(!(expr)) {std::fprintf(stderr,"line %d %s failed\n",__LINE__,#expr); std::exit(3);} } while(0)
#define CHECK(expr) do { int rc_=(expr); if(rc_) {std::fprintf(stderr,"line %d %s rc=%d\n",__LINE__,#expr,rc_); std::exit(4);} } while(0)
Stats stats() {
    Stats s{};
    CHECK(a.stats(ctx,&s));
    return s;
}
void done() {
    auto s=stats();
    REQUIRE(!s.handles && !s.storages && !s.failed);
    for(auto& p:s.pd) REQUIRE(p.free_bytes==p.capacity && p.largest_free==p.capacity);
    CHECK(a.close(&ctx));
    REQUIRE(!ctx);
}
void release(ID& id) {
    CHECK(a.release(ctx,&id));
    REQUIRE(!id);
}
ID alloc(uint64_t rows,uint64_t cols,uint32_t mode) {
    ID id=0;
    CHECK(a.alloc(ctx,rows,cols,mode,&id));
    return id;
}
void compare(ID id,const Data& ref,float scale=1.f,float bias=0.f) {
    Data result(ref.size());
    CHECK(a.download(ctx,id,result.data(),result.size()*4));
    for(size_t i=0;i<ref.size();i++) {
        float expected=scale*ref[i]+bias;
        if(result[i]!=expected) {
            std::fprintf(stderr,"id=%lu index=%zu expected=%.9g got=%.9g\n",id,i,expected,result[i]);
            std::exit(5);
        }
    }
}
void prepare(ID& id,const Data& data,unsigned p,unsigned rows,unsigned cols,bool alias) {
    auto root=alloc(rows+(alias?2:0),cols,1+p);
    if(alias) {
        Data extended(data.size()+cols*2,-234.f);
        std::memcpy(extended.data()+cols,data.data(),data.size()*4);
        CHECK(a.upload(ctx,root,extended.data(),extended.size()*4));
        CHECK(a.view(ctx,root,cols,rows,cols,cols,1,&id));
        release(root);
    } else {
        CHECK(a.upload(ctx,root,data.data(),data.size()*4));
        id=root;
    }
}
void verify(unsigned rows,unsigned cols,bool all,bool alias) {
    CHECK(a.open(0,nullptr,&ctx));
    Data input[2]={Data(rows*cols),Data(rows*cols)},sum(rows*cols);
    ID x[2]{};
    for(size_t i=0;i<sum.size();i++) {
        input[0][i]=float(int((i*73+i/7)%1051)-511)*.125f;
        input[1][i]=float(int((i*11+i/31)%1021)-599)*.25f;
        sum[i]=input[0][i]+input[1][i];
    }
    for(unsigned p=0;p<2;p++) prepare(x[p],input[p],p,rows,cols,alias);
    auto before=stats();
    Receipt r{};
    ID out=0;
    uint32_t op=all?K2RT_COLLECTIVE_ALL_REDUCE_SUM:K2RT_COLLECTIVE_REDUCE_SCATTER_SUM;
    CHECK(c.reduce(ctx,op,K2RT_COLLECTIVE_F32,x[0],x[1],&out,&r));
    auto after=stats();
    REQUIRE(r.rows==rows && r.cols==cols && r.operation==op && r.transport==K2RT_COLLECTIVE_HOST_STAGING);
    REQUIRE(after.handles==3 && after.storages==3 && !after.failed);
    REQUIRE(r.pid[0] && r.pid[1] && r.pid[0]!=r.pid[1]);
    k2rt_tensor_info_v1 y{};
    CHECK(a.info(ctx,out,&y));
    REQUIRE(y.initialized && y.storage!=x[0] && y.storage!=x[1]);
    REQUIRE(y.placement==(all?K2RT_TENSOR_REPLICATE:K2RT_TENSOR_ROWS));
    uint64_t parts[2]={rows==1?1u:rows/2,rows==1?0u:rows-rows/2};
    for(unsigned p=0;p<2;p++) {
        REQUIRE(r.row0[p]==(p && rows>1?parts[0]:0) && r.local_rows[p]==parts[p]);
        REQUIRE(y.local_rows[p]==(all?rows:parts[p]));
        auto local=4*cols*parts[p],remote=4*cols*parts[1-p];
        REQUIRE(r.h2d_bytes[p]==(all?local+remote:local));
        REQUIRE(r.d2h_bytes[p]==(all?local+remote:remote));
        REQUIRE(r.local_bytes[p]==(rows==1?local:(all?2:1)*local));
        REQUIRE(r.sdk_calls[p]==(rows==1?(p?0:2):(all?3:2)));
        REQUIRE(r.sdk_calls[p]==r.stream_waits[p]);
        REQUIRE(after.pd[p].launches-before.pd[p].launches==r.sdk_calls[p]);
        REQUIRE(after.pd[p].h2d_bytes-before.pd[p].h2d_bytes==r.h2d_bytes[p]);
        REQUIRE(after.pd[p].d2h_bytes-before.pd[p].d2h_bytes==r.d2h_bytes[p]);
        compare(x[p],input[p]);
        release(x[p]);
    }
    compare(out,sum);
    // Force each entire replica through a distinct, pinned device consumer.
    // A ROWS result propagates its uneven intervals via like().
    for(unsigned p=0;p<(all?2u:1u);p++) {
        ID scaled=0;
        if(all) scaled=alloc(rows,cols,p+1);
        else CHECK(a.like(ctx,out,cols,&scaled));
        auto s0=stats();
        CHECK(a.run(ctx,K2RT_TENSOR_SCALE,out,0,scaled,-.5f,17));
        auto s1=stats();
        for(unsigned q=0;q<2;q++) {
            REQUIRE(s1.pd[q].h2d_bytes==s0.pd[q].h2d_bytes && s1.pd[q].d2h_bytes==s0.pd[q].d2h_bytes);
            REQUIRE(s1.pd[q].launches-s0.pd[q].launches==uint64_t(!all || p==q));
        }
        compare(scaled,sum,-.5f,17);
        release(scaled);
    }
    release(out);
    Stats final=stats();
    done();
    std::printf("{\"op\":%u,\"rows\":%u,\"cols\":%u,\"words_checked\":%zu,"
        "\"wall_ns\":%lu,\"add_wall_ns\":%lu,\"pd\":[",
        op,rows,cols,sum.size()*(all?5:4),r.wall_ns,r.add_wall_ns);
    for(unsigned p=0;p<2;p++) {
        std::printf("%s{\"pid\":%u,\"pd\":%u,\"row0\":%lu,\"rows\":%lu,\"local_bytes\":%lu,"
            "\"h2d\":%lu,\"d2h\":%lu,\"h2d_calls\":%lu,\"d2h_calls\":%lu,"
            "\"submits\":%lu,\"waits\":%lu,\"with_consumer\":%lu,"
            "\"add_submit_ns\":%lu,\"add_wait_ns\":%lu,\"extra_pool\":%lu,"
            "\"free\":%lu,\"capacity\":%lu,\"peak\":%lu}",
            p?",":"",r.pid[p],p,r.row0[p],r.local_rows[p],r.local_bytes[p],
            r.h2d_bytes[p],r.d2h_bytes[p],r.h2d_calls[p],r.d2h_calls[p],r.sdk_calls[p],
            r.stream_waits[p],final.pd[p].launches,r.add_submit_ns[p],r.add_wait_ns[p],
            r.extra_pool_bytes[p],final.pd[p].free_bytes,final.pd[p].capacity,final.pd[p].peak_bytes);
    }
    std::printf("],\"phases\":[");
    for(unsigned q=0;q<3;q++) {
        auto& t=r.phase[q];
        std::printf("%s{\"local\":[%lu,%lu],\"staged_from\":[%lu,%lu],\"chunks\":[%lu,%lu],"
             "\"h2d_ns\":[%lu,%lu],\"d2h_ns\":[%lu,%lu],\"host_ns\":%lu,\"wall_ns\":%lu}",
             q?",":"",t.local_d2d[0],t.local_d2d[1],t.staged[0],t.staged[1],
             t.stage_chunks[0],t.stage_chunks[1],t.h2d_ns[0],t.h2d_ns[1],t.d2h_ns[0],t.d2h_ns[1],
             t.host_memcpy_ns,t.wall_ns);
    }
    std::puts("]}");
}
void failure(bool pressure,bool late) {
    // A row occupies 512 bytes. Input per domain 4096, two temporaries
    // 4096 and sum 2048. For late failure, leave <4096 contiguous after
    // freeing the two temporaries via an odd row count on PD0.
    unsigned rows=late?9:8;
    uint64_t cap=late?12288:8192;
    k2rt_tensor_options_v1 opts{{cap,cap},0,0};
    CHECK(a.open(0,pressure?&opts:nullptr,&ctx));
    auto x=alloc(rows,128,1),w=alloc(rows,128,2);
    Data v(rows*128,1.f);
    CHECK(a.upload(ctx,x,v.data(),v.size()*4));
    CHECK(a.upload(ctx,w,v.data(),v.size()*4));
    auto before=stats();
    ID out=0;
    Receipt r{};r.rows=111;
    int code=c.reduce(ctx,late?2:1,1,x,w,&out,&r);
    auto after=stats();
    REQUIRE(!out && r.rows==111 && r.wall_ns==0);
    if(pressure) {
        REQUIRE(code==K2RT_NOMEM && !after.failed && after.handles==2 && after.storages==2);
        for(int p=0;p<2;p++) {
            REQUIRE(before.pd[p].free_bytes==after.pd[p].free_bytes);
            REQUIRE(before.pd[p].largest_free==after.pd[p].largest_free);
        }
        compare(x,v); compare(w,v);
        release(x);release(w);done();
    } else {
        REQUIRE(code==K2RT_BACKEND && after.failed && after.pd[1].sdk);
        REQUIRE(a.release(ctx,&x)==K2RT_FAILED);
        REQUIRE(a.close(&ctx)==K2RT_RELEASE && !ctx);
    }
    std::printf("{\"status\":%d,\"retired\":%u,\"sdk1\":%d,\"launches\":[%lu,%lu]}\n",
          code,after.failed,after.pd[1].sdk,after.pd[0].launches,after.pd[1].launches);
}
void negative() {
    CHECK(a.open(0,nullptr,&ctx));
    auto x=alloc(8,128,1),w=alloc(8,128,2),z=alloc(8,128,2);
    Data data(1024,2);
    CHECK(a.upload(ctx,x,data.data(),4096));
    CHECK(a.upload(ctx,w,data.data(),4096));
    ID out=0,alias=0,one0=0,one1=0;
    CHECK(a.view(ctx,x,0,8,128,128,1,&alias));
    CHECK(a.view(ctx,x,0,1,128,128,1,&one0));
    CHECK(a.view(ctx,w,0,1,128,128,1,&one1));
    Receipt r{}; r.cols=321;
    REQUIRE(c.reduce(ctx,1,2,x,w,&out,&r)==K2RT_UNSUPPORTED);
    REQUIRE(c.reduce(ctx,9,1,x,w,&out,&r)==K2RT_UNSUPPORTED);
    REQUIRE(c.reduce(ctx,1,1,w,x,&out,&r)==K2RT_INVALID);
    REQUIRE(c.reduce(ctx,1,1,x,alias,&out,&r)==K2RT_INVALID);
    REQUIRE(c.reduce(ctx,1,1,x,z,&out,&r)==K2RT_INVALID);
    REQUIRE(c.reduce(ctx,1,1,x,one1,&out,&r)==K2RT_INVALID);
    REQUIRE(c.reduce(ctx,1,1,one0,one1,&out,&r)==K2RT_UNSUPPORTED);
    REQUIRE(c.reduce(ctx,1,1,x,w,&x,&r)==K2RT_INVALID);
    std::thread wrong([&]{REQUIRE(c.reduce(ctx,1,1,x,w,&out,&r)==K2RT_OWNER);});
    wrong.join();
    auto stale=alias;
    release(alias);
    REQUIRE(c.reduce(ctx,1,1,stale,w,&out,&r)==K2RT_INVALID);
    REQUIRE(!out && r.cols==321 && !stats().graphs);
    release(one0);release(one1);release(x);release(w);release(z);done();
    std::puts("{\"negative\":true}");
}
}
int main(int argc,char **argv) {
    if(argc!=2)return 2;
    uint32_t written=0;
    k2rt_request req{1,0,0,0,sizeof a};
    CHECK(k2rt_tensor_get_api(&req,&a,&written));
    REQUIRE(written==sizeof a);
    req.table_capacity=sizeof c-1;
    REQUIRE(k2rt_collective_get_api(&req,&c,&written)==K2RT_VERSION && !written && !c.reduce);
    req.table_capacity=sizeof c;
    CHECK(k2rt_collective_get_api(&req,&c,&written));
    REQUIRE(written==sizeof c && c.major==1 && c.bytes==written);
    auto mode=[&](const char *s){return !std::strcmp(argv[1],s);};
    if(mode("scatter"))verify(129,256,false,false);
    else if(mode("all"))verify(129,256,true,false);
    else if(mode("single"))verify(1,256,true,false);
    else if(mode("tail"))verify(1025,2048,true,false);
    else if(mode("alias"))verify(17,129,true,true);
    else if(mode("negative"))negative();
    else if(mode("pressure"))failure(true,false);
    else if(mode("late"))failure(true,true);
    else if(mode("fault"))failure(false,false);
    else return 2;
}
