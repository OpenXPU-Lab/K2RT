#include "k2rt_tensor.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>
#define TRY(expr) do { int rc_=(expr); if(rc_) {std::fprintf(stderr,"line %d %s rc=%d\n",__LINE__,#expr,rc_); std::exit(3);} } while(0)
namespace {
using Id=k2rt_tensor;
using Node=k2rt_tensor_node_v1;
using Data=std::vector<float>;
using Ctx=k2rt_tensor_context;
using Stats=k2rt_tensor_stats_v1;
k2rt_tensor_api_v1 a{};
Ctx *ctx=nullptr;
Stats before{},after{};
uint32_t mode=0;
uint64_t arena=0,words=0;
uint64_t mismatches=0;
double max_error=0;
std::vector<uint64_t> times;
auto tick() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
uint64_t number(const char *s,uint64_t limit) {
    char *end=nullptr;
    unsigned long long n=std::strtoull(s,&end,10);
    assert(n && n<=limit && end && !*end);
    return n;
}
Stats stats() {
    Stats s{};
    TRY(a.stats(ctx,&s));
    return s;
}
Id alloc(uint64_t m,uint64_t k,uint32_t policy=0) {
    Id id=0;
    TRY(a.alloc(ctx,m,k,policy,&id));
    return id;
}
Id like(Id x,uint64_t n) {
    Id id=0;
    TRY(a.like(ctx,x,n,&id));
    return id;
}
void upload(Id id,const Data& v) { TRY(a.upload(ctx,id,v.data(),v.size()*4)); }
Data download(Id id,uint64_t n) {
    Data v(n);
    TRY(a.download(ctx,id,v.data(),n*4));
    return v;
}
void expect(Id id,const Data& ref,double tol=0) {
    auto y=download(id,ref.size());
    double local=0,sum_sq=0,ref_sq=0;
    uint64_t rejected=0;
    for(size_t i=0;i<ref.size();i++) {
        double err=std::abs(double(y[i])-ref[i]);
        if(!(err<=tol)) {
            if(!rejected) std::fprintf(stderr,"id=%llu first=%zu actual=%a expected=%a err=%.12g\n",
                                        (unsigned long long)id,i,double(y[i]),double(ref[i]),err);
            ++rejected;
        }
        if(std::isfinite(err)){
            max_error=std::max(max_error,err);
            local=std::max(local,err);
        }
        sum_sq+=err*err;
        ref_sq+=double(ref[i])*ref[i];
    }
    words+=ref.size(); mismatches+=rejected;
    std::fprintf(stderr,"checked id=%lu words=%lu mismatch=%lu max_abs_error=%.9g rel_l2=%.9g tolerance=%g\n",
                 id,ref.size(),rejected,local,ref_sq?std::sqrt(sum_sq/ref_sq):std::sqrt(sum_sq),tol);
}
void release(Id id) { TRY(a.release(ctx,&id)); assert(!id); }
void graph(std::initializer_list<Node> nodes,unsigned rounds) {
    before=stats();
    for(unsigned q=0;q<rounds;q++) {
        uint64_t start=tick();
        TRY(a.graph(ctx,nodes.begin(),nodes.size()));
        times.push_back(tick()-start);
    }
    after=stats();
    for(unsigned p=0;p<2;p++) {
        auto& u=before.pd[p];
        auto& v=after.pd[p];
        assert(v.h2d_bytes==u.h2d_bytes && v.d2h_bytes==u.d2h_bytes);
        if(v.launches>u.launches) assert(v.waits==u.waits+rounds);
    }
    assert(after.graphs==before.graphs+rounds && after.nodes==before.nodes+rounds*nodes.size());
}
void chain(unsigned rounds) {
    const int m=128,k=4096;
    auto x=alloc(m,k),s=like(x,1),z=like(s,1);
    Data v(m*k),sum(m),out(m);
    for(int i=0;i<m;i++) {
        for(int j=0;j<k;j++) sum[i]+=(v[i*k+j]=(i*37+j*13)%23-11);
        out[i]=-.5f*sum[i]+17;
    }
    upload(x,v);
    graph({{K2RT_TENSOR_SUM_LAST,0,x,0,s,0,0},{K2RT_TENSOR_SCALE,0,s,0,z,-.5f,17}},rounds);
    expect(s,sum); expect(z,out);
    release(s); release(x); release(z);
}
void matrix(unsigned rounds) {
    const int m=128,k=128,n=256;
    uint32_t placement=(mode==K2RT_TENSOR_ROWS) ? uint32_t(K2RT_TENSOR_REPLICATE):0;
    auto x=alloc(m,k),w=alloc(k,n,placement),b=alloc(1,n,placement);
    auto y=like(x,n),q=like(x,n),r=like(x,n),z=like(x,k);
    Data X(m*k),W(k*n),B(n),Y(m*n),Q(m*n),R(m*n),Z(m*k);
    for(int i=0;i<m*k;i++) X[i]=(i%29-14)*.125f;
    for(int i=0;i<n*k;i++) W[i]=(i%13-6)*.0625f;
    for(int i=0;i<n;i++) B[i]=(i%7-3)*.125f;
    for(int i=0;i<m;i++) for(int j=0;j<n;j++) {
        auto& val=Y[i*n+j];
        for(int h=0;h<k;h++) val+=X[i*k+h]*W[h*n+j];
        Q[i*n+j]=val+B[j];
        R[i*n+j]=std::max(Q[i*n+j],0.f);
    }
    for(int i=0;i<m;i++) for(int j=0;j<k;j++) for(int h=0;h<n;h++)
        Z[i*k+j]+=R[i*n+h]*W[j*n+h];
    upload(x,X); upload(w,W); upload(b,B);
    graph({{K2RT_TENSOR_MM,0,x,w,y,0,0},{K2RT_TENSOR_BIAS,0,y,b,q,0,0},
           {K2RT_TENSOR_RELU,0,q,0,r,0,0},{K2RT_TENSOR_LINEAR,0,r,w,z,0,0}},rounds);
    expect(y,Y); expect(q,Q); expect(r,R); expect(z,Z);
    for(auto id:{x,w,b,y,q,r,z}) release(id);
}
void activate(unsigned rounds) {
    const int m=64,k=128;
    auto x=alloc(m,k),s=like(x,k),g=like(x,k),q=like(x,k),z=like(x,k),p=like(x,k);
    Data X(m*k),S(m*k),G(m*k),Q(m*k),Z(m*k),P(m*k);
    for(int i=0;i<m;i++) {
        double total=0;
        for(int j=i*k;j<(i+1)*k;j++) {
            double t=X[j]=(j%31-15)/8.f;
            S[j]=t/(1+std::exp(-t));
            G[j]=.5*t*(1+std::erf(t/std::sqrt(2.)));
            Q[j]=S[j]*G[j];
            Z[j]=Q[j]+X[j];
            total+=std::exp(Z[j]);
        }
        for(int j=i*k;j<(i+1)*k;j++) P[j]=std::exp(Z[j])/total;
    }
    upload(x,X);
    graph({{K2RT_TENSOR_SILU,0,x,0,s,0,0},{K2RT_TENSOR_GELU,0,x,0,g,0,0},
           {K2RT_TENSOR_MUL,0,s,g,q,0,0},{K2RT_TENSOR_ADD,0,q,x,z,0,0},
           {K2RT_TENSOR_SOFTMAX_LAST,0,z,0,p,0,0}},rounds);
    expect(s,S,2e-5); expect(g,G,2e-5); expect(q,Q,5e-5); expect(z,Z,5e-5); expect(p,P,1e-5);
    for(auto id:{x,s,g,q,z,p}) release(id);
}
void views(unsigned rounds) {
    const int m=80,k=128;
    Id x=alloc(m,k),slice=0,dense=0;
    Data X(m*k),ref((m-8)*32),out(ref.size());
    for(int i=0;i<m*k;i++) X[i]=(i*13)%127-63;
    for(int i=0;i<m-8;i++) for(int j=0;j<32;j++) {
        float v=ref[i*32+j]=X[(i+4)*k+8+2*j];
        out[i*32+j]=-2*v+1;
    }
    TRY(a.view(ctx,x,4*k,m-8,k,k,1,&dense));
    TRY(a.view(ctx,dense,8,m-8,32,k,2,&slice));
    assert(a.upload(ctx,dense,X.data(),(m-8)*k*4)==K2RT_INVALID);
    upload(x,X);
    release(dense); release(x);
    k2rt_tensor_info_v1 info{};
    TRY(a.info(ctx,slice,&info));
    assert(info.refs==1 && info.is_view && info.initialized && info.offset==4*k+8);
    auto y=like(slice,32),z=like(y,32);
    assert(a.download(ctx,slice,X.data(),out.size()*4)==K2RT_UNSUPPORTED);
    graph({{K2RT_TENSOR_PACK,0,slice,0,y,0,0},{K2RT_TENSOR_SCALE,0,y,0,z,-2,1}},rounds);
    expect(y,ref); expect(z,out);
    for(auto id:{slice,y,z}) release(id);
}
void stress(unsigned rounds) {
    uint64_t seed=123456;
    Id slots[32]{};
    before=stats();
    for(unsigned q=0;q<rounds;q++) {
        seed=seed*6364136223846793005ull+1;
        auto &s=slots[(seed>>32)%32];
        if(s) release(s);
        uint64_t m=2+((seed>>40)%62),k=16+(seed>>48)%384;
        // The high-capacity mode uses 2..63 MiB requests at 2 GiB per PD,
        // plus variable tails. This tests allocation, never data bandwidth.
        if(arena>=(2048ull<<20)) k+=262144;
        s=alloc(m,k);
    }
    for(auto s:slots) if(s) release(s);
    after=stats();
}
void capacity(unsigned rounds) {
    assert(mode==0 && arena>=(4352ull<<20));
    before=stats();
    for(unsigned q=0;q<rounds;q++) {
        Id x=alloc(524288,4096);
        k2rt_tensor_info_v1 info{};
        TRY(a.info(ctx,x,&info));
        assert(info.placement==K2RT_TENSOR_ROWS && info.local_rows[0]+info.local_rows[1]==524288);
        auto s=stats();
        for(unsigned p=0;p<2;p++)
            assert(s.pd[p].free_bytes+info.local_rows[p]*4096*4==arena);
        release(x);
    }
    after=stats();
}
void negative() {
    Id x=alloc(64,128),y=like(x,128),z=like(x,128),bad=427;
    Data X(64*128,1);
    assert(a.view(ctx,x,UINT64_MAX,1,1,1,1,&bad)==K2RT_INVALID && bad==427);
    assert(a.view(ctx,x,1,64,128,128,1,&bad)==K2RT_INVALID && bad==427);
    assert(a.view(ctx,x,0,1,UINT64_MAX,128,1,&bad)==K2RT_INVALID && bad==427);
    assert(a.run(ctx,1,x,0,y,0,0)==K2RT_INVALID);
    assert(a.download(ctx,x,X.data(),X.size()*4)==K2RT_INVALID);
    assert(a.upload(ctx,x,X.data(),X.size())==K2RT_INVALID);
    upload(x,X);
    assert(a.run(ctx,1,x,0,x,0,0)==K2RT_INVALID);
    assert(a.run(ctx,1,x,0,z,NAN,0)==K2RT_INVALID);
    assert(a.run(ctx,999,x,0,y,0,0)==K2RT_UNSUPPORTED);
    assert(a.alloc(ctx,128,1u<<22,0,&bad)==K2RT_NOMEM && bad==427);
    Node invalid[]={{1,0,x,0,y,0,0},{2,0,y,z,z,0,0}};
    assert(a.graph(ctx,invalid,2)==K2RT_INVALID);
    assert(a.download(ctx,y,X.data(),X.size()*4)==K2RT_INVALID);
    assert(!stats().nodes && !stats().pd[0].launches && !stats().pd[1].launches);
    k2rt_tensor_info_v1 info{};
    std::thread wrong([&]{assert(a.info(ctx,x,&info)==K2RT_OWNER);});
    wrong.join();
    pid_t pid=fork();
    assert(pid>=0);
    if(!pid) _exit(a.info(ctx,x,&info)==K2RT_OWNER ? 0:1);
    int status=0;
    assert(waitpid(pid,&status,0)==pid && WIFEXITED(status) && !WEXITSTATUS(status));
    release(x); release(y); release(z);
    assert(a.info(ctx,x,&info)==K2RT_INVALID);
    assert(a.release(ctx,&x)==K2RT_INVALID);
    Id bulk=alloc(2048,1280);
    Data large(2048*1280);
    for(size_t i=0;i<large.size();i++) large[i]=float(i%999);
    upload(bulk,large); expect(bulk,large); release(bulk);
}
void failure() {
    auto x=alloc(64,128),y=like(x,128),z=like(x,128);
    Data X(64*128,1);
    Node ops[]={{1,0,x,0,y,0,0},{1,0,y,0,z,0,0}};
    int rc=a.upload(ctx,x,X.data(),X.size()*4);
    if(!rc) rc=a.graph(ctx,ops,2);
    assert(rc==K2RT_BACKEND && stats().failed && stats().pd[1].sdk);
    assert(a.download(ctx,y,X.data(),X.size()*4)==K2RT_FAILED);
    assert(a.release(ctx,&x)==K2RT_FAILED);
    assert(a.close(&ctx)==K2RT_RELEASE && !ctx);
}
}
int main(int argc,char **argv) {
    if(argc<3 || argc>5) return 2;
    auto which=[&](const char *s){return !std::strcmp(argv[1],s);};
    const char *modes[]={"auto","pd0","pd1","rows"};
    for(mode=0;mode<4;mode++) if(!std::strcmp(argv[2],modes[mode])) break;
    if(mode>=4) return 2;
    unsigned rounds=argc>3?number(argv[3],1000000):1;
    arena=(argc>4?number(argv[4],7680):64)<<20;
    k2rt_request req{1,0,0,0,sizeof a};
    uint32_t written=0;
    TRY(k2rt_tensor_get_api(&req,&a,&written));
    assert(written==sizeof a && a.bytes==written && a.major==1 && !a.minor);
    k2rt_tensor_options_v1 options{{arena,arena},mode,0};
    TRY(a.open(0,&options,&ctx));
    if(which("chain")) chain(rounds);
    else if(which("matrix")) matrix(rounds);
    else if(which("activate")) activate(rounds);
    else if(which("views")) views(rounds);
    else if(which("stress")) stress(rounds);
    else if(which("capacity")) capacity(rounds);
    else if(which("negative")) negative();
    else if(which("failure")) {failure(); return 0;}
    else {TRY(a.close(&ctx)); return 2;}
    auto s=stats();
    assert(!s.failed && !s.handles && !s.storages);
    for(auto& p:s.pd) assert(p.capacity==p.free_bytes && p.capacity==p.largest_free);
    auto old=ctx;
    TRY(a.close(&ctx));
    Stats tmp{};
    assert(!ctx && a.stats(old,&tmp)==K2RT_OWNER);
    std::printf("{\"case\":\"%s\",\"mode\":\"%s\",\"rounds\":%u,\"checked_words\":%lu,"
        "\"mismatches\":%lu,\"max_abs_error\":%.9g,\"graphs\":%lu,\"nodes\":%lu,\"graph_ns\":[",
        argv[1],argv[2],rounds,words,mismatches,max_error,s.graphs,s.nodes);
    for(size_t i=0;i<times.size();i++) std::printf("%s%lu",i?",":"",times[i]);
    std::printf("],\"pd\":[");
    for(unsigned p=0;p<2;p++) {
        auto& t=s.pd[p];
        std::printf("%s{\"pd\":%u,\"pid\":%u,\"generation\":%lu,\"stream\":%lu,\"capacity\":%lu,"
             "\"free\":%lu,\"largest\":%lu,\"peak\":%lu,\"granted\":%lu,\"reused\":%lu,"
             "\"h2d\":%lu,\"d2h\":%lu,\"h2d_calls\":%lu,\"d2h_calls\":%lu,\"launches\":%lu,"
             "\"waits\":%lu,\"submit_ns\":%lu,\"wait_ns\":%lu,\"h2d_ns\":%lu,\"d2h_ns\":%lu,"
             "\"graph_h2d\":%lu,\"graph_d2h\":%lu,\"last_start_ns\":%lu,\"last_end_ns\":%lu}",
             p?",":"",t.pd,t.pid,t.generation,t.stream,t.capacity,t.free_bytes,t.largest_free,
             t.peak_bytes,t.granted,t.reused,t.h2d_bytes,t.d2h_bytes,t.h2d_calls,t.d2h_calls,
             t.launches,t.waits,t.submit_ns,t.wait_ns,t.h2d_ns,t.d2h_ns,
             after.pd[p].h2d_bytes-before.pd[p].h2d_bytes,after.pd[p].d2h_bytes-before.pd[p].d2h_bytes,
             t.last_start_ns,t.last_end_ns);
    }
    std::puts("]}");
    return mismatches?4:0;
}
