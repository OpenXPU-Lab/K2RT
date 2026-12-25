#include "k2rt_pool_compute.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <unistd.h>

namespace {
using Clock=std::chrono::steady_clock;
constexpr unsigned guard=256, capacity=4u<<20;
using Bytes=std::vector<unsigned char>;
struct Error {int line, rc;};
#define CHECK(expr) do {if(!(expr)) throw Error{__LINE__,K2RT_INVALID};} while(0)
#define CALL(expr) do {int status=(expr); if(status) throw Error{__LINE__,status};} while(0)
template<class T> void get(T& table,decltype(k2rt_pool_compute_get_api) *fn) {
    uint32_t written=0;
    k2rt_request req{1,0,0,0,sizeof table};
    CALL(fn(&req,&table,&written));
    CHECK(written==sizeof table && table.major==1 && !table.minor && table.bytes==written);
}
struct Region {
    Bytes bytes;
    uint64_t key;
    explicit Region(size_t n,uint64_t key=0):bytes(n+2*guard,0xa5),key(key) {
        std::fill(bytes.begin()+guard,bytes.end()-guard,0);
    }
    unsigned char *data() {return bytes.data()+guard;}
    size_t size() const {return bytes.size()-2*guard;}
};
int xv(int i,int j,int round,int pd) {return (((i+round*7+pd*11)%29+3)*(j%64+5)+j%13)%25-12;}
int wv(int o,int j) {return ((o%31+7)*(j%64+11)+j%17)%23-11;}
Bytes read_input(const char *file,size_t bytes) {
    std::ifstream in(file,std::ios::binary);
    Bytes result(bytes);
    CHECK(in.read(reinterpret_cast<char*>(result.data()),bytes) && in.peek()==EOF && !in.bad());
    CHECK(std::find(result.begin(),result.end(),128)==result.end());
    return result;
}
struct Round {uint64_t ns=0, requests=0, reuse=0, hits=0, h2d=0, d2h=0;};
}
int main(int argc,char **argv) {
    if(argc!=4 && argc!=6) return 2;
    const std::string mode=argv[1],rank=argv[2],profile=argv[3];
    const bool audit=mode=="audit", custom=argc==6;
    if((mode!="single" && mode!="run" && !audit) || (rank!="0" && rank!="1") ||
       (profile!="small" && profile!="medium") || (audit && custom)) return 2;
    const unsigned rounds=mode=="run"?4:1,pd=rank=="1";
    const unsigned m=profile=="small"?32:128,n=profile=="small"?128:1024,k=n;
    k2rt_buffer_api_v1 b{};
    k2rt_pool_api_v1 pool{};
    k2rt_pool_compute_api_v1 compute{};
    k2rt_context *owner=nullptr;
    k2rt_state_v1 state{};
    k2rt_pool_stats_v1 stats{};
    std::array<Round,4> history{};
    Error error{};
    try {
        get(b,k2rt_buffer_get_api); get(pool,k2rt_pool_get_api); get(compute,k2rt_pool_compute_get_api);
        Region x(m*k),w(n*k,101),y(m*n*4),mx(16,102),mw(16,103),my(16);
        std::array<Region*,6> regions{&x,&w,&y,&mx,&mw,&my};
        Bytes supplied;
        if(custom) {
            auto weights=read_input(argv[4],w.size());
            std::memcpy(w.data(),weights.data(),w.size());
            supplied=read_input(argv[5],rounds*x.size());
        } else {
            for(unsigned o=0;o<n;o++) for(unsigned j=0;j<k;j++) w.data()[o*k+j]=wv(o,j);
        }
        const float scale=127;
        for(auto *r:{&mx,&mw}) for(int j=0;j<4;j++) std::memcpy(r->data()+j*4,&scale,4);
        std::ofstream out("y.bin",std::ios::binary|std::ios::trunc);
        CHECK(out.good());
        CALL(k2rt_pool_compute_open_kl1(pd,&owner));
        CALL(pool.create(owner,capacity));
        CALL(b.query(owner,&state));
        CHECK(state.pd==pd && state.generation && state.stream && state.allocated_mask==1);
        const auto pinned=w.bytes.size()+2*576,peak=pinned+x.bytes.size()+y.bytes.size()+576;
        const auto uploads=w.bytes.size()+mx.bytes.size()+mw.bytes.size();
        const auto scratch=x.bytes.size()+y.bytes.size()+my.bytes.size();
        for(unsigned r=0;r<rounds;r++) {
            if(custom) std::memcpy(x.data(),supplied.data()+r*x.size(),x.size());
            else for(unsigned i=0;i<m;i++) for(unsigned j=0;j<k;j++) x.data()[i*k+j]=xv(i,j,r,pd);
            k2rt_pool_fc_i8_v1 d{};
            d.m=m; d.n=n; d.k=k; d.guard_bytes=guard;
            std::array<k2rt_pool_lease_v1*,6> leases{&d.x,&d.w,&d.y,&d.x_max,&d.w_max,&d.y_max};
            for(unsigned j=0;j<6;j++) {
                auto& v=*regions[j];
                CALL(pool.acquire(owner,v.bytes.size(),64,v.key,v.key && !r?v.bytes.data():nullptr,leases[j]));
                if(!v.key) {
                    k2rt_pool_ticket_v1 ticket{};
                    CALL(pool.submit(owner,leases[j],v.bytes.data(),v.bytes.size(),&ticket));
                    CALL(pool.wait(owner,&ticket));
                }
            }
            if(!audit) {
                auto start=Clock::now();
                CALL(compute.fc_i8(owner,&d));
                history[r].ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
                CHECK(history[r].ns);
            }
            for(unsigned j=0;j<6;j++) {
                auto& v=*regions[j];
                Bytes read(v.bytes.size());
                CALL(pool.download(owner,leases[j],0,read.data(),read.size()));
                CHECK(std::equal(read.begin(),read.begin()+guard,v.bytes.begin()) &&
                      std::equal(read.end()-guard,read.end(),v.bytes.end()-guard));
                if(audit || (j!=2 && j!=5)) CHECK(read==v.bytes);
                if(j==2 && !audit) {
                    for(unsigned i=0;i<m;i++) for(unsigned o=0;o<n;o++) {
                        int sum=0;
                        for(unsigned t=0;t<k;t++) sum+=int(int8_t(x.data()[i*k+t]))*int(int8_t(w.data()[o*k+t]));
                        float actual;
                        std::memcpy(&actual,read.data()+guard+4*(i*n+o),4);
                        CHECK(actual==float(sum));
                    }
                    out.write(reinterpret_cast<char*>(read.data()+guard),v.size());
                    CHECK(out.good());
                }
            }
            for(auto *l:leases) CALL(pool.release(owner,l));
            CALL(pool.stats(owner,&stats));
            CHECK(stats.pd==pd && stats.stream==state.stream && stats.generation==state.generation &&
                  stats.owner==uintptr_t(owner) && stats.capacity==capacity && !stats.failed &&
                  stats.requests==6*(r+1) && stats.granted==stats.requests && stats.reused==6*r &&
                  stats.resident_hits==3*r && stats.pinned_bytes==pinned && !stats.deferred_bytes &&
                  stats.peak_bytes==peak && stats.free_bytes==capacity-pinned && stats.backing_allocs==1 &&
                  stats.h2d_bytes==uploads+(r+1)*scratch && stats.d2h_bytes==(r+1)*(uploads+scratch));
            history[r]={history[r].ns,stats.requests,stats.reused,stats.resident_hits,stats.h2d_bytes,stats.d2h_bytes};
        }
        out.close(); CHECK(out.good());
        for(auto *v:regions) if(v->key) CALL(pool.evict(owner,v->key));
        k2rt_pool_stats_v1 end{};
        CALL(pool.stats(owner,&end));
        CHECK(end.free_bytes==capacity && end.largest_free==capacity && !end.pinned_bytes);
    } catch(Error e) {error=e;} catch(...) {error={__LINE__,K2RT_BACKEND};}
    int drain=0,close=0;
    if(owner) {
        if(error.rc) drain=b.drain(owner);
        close=b.close(&owner,&state);
    }
    if(error.rc || drain || close || owner || !state.consumed || state.channel || state.failed ||
       state.allocated_mask || state.release_error || state.serial!=3+rounds*(audit?9:10)) {
        std::fprintf(stderr,"ERROR line=%d rc=%d sdk=%d op=%u channel=%u drain=%d close=%d consumed=%u free_error=%d\n",
            error.line,error.rc,state.primary,state.operation,state.channel,drain,close,state.consumed,state.release_error);
        return 3;
    }
    std::ofstream receipt("receipt.json");
    receipt<<"{\"mode\":\""<<mode<<"\",\"profile\":\""<<profile<<"\",\"custom\":"<<custom<<",\"pd\":"<<pd
           <<",\"pci\":256,\"model\":0,\"pid\":"<<getpid()<<",\"stream\":"<<state.stream
           <<",\"generation\":"<<state.generation<<",\"serial\":"<<state.serial
           <<",\"m\":"<<m<<",\"n\":"<<n<<",\"k\":"<<k<<",\"capacity\":"<<capacity
           <<",\"peak_bytes\":"<<stats.peak_bytes<<",\"pinned_bytes\":"<<stats.pinned_bytes
           <<",\"backing_allocs\":"<<stats.backing_allocs<<",\"consumed\":"<<state.consumed
           <<",\"release_error\":"<<state.release_error<<",\"allocated_mask\":"<<state.allocated_mask
           <<",\"guard_checks\":"<<12*rounds<<",\"rounds\":[";
    for(unsigned i=0;i<rounds;i++) {
        auto& r=history[i];
        receipt<<(i?",":"")<<"{\"compute_wait_ns\":"<<r.ns<<",\"requests\":"<<r.requests
               <<",\"reused\":"<<r.reuse<<",\"resident_hits\":"<<r.hits
               <<",\"h2d_bytes\":"<<r.h2d<<",\"d2h_bytes\":"<<r.d2h<<"}";
    }
    receipt<<"]}\n"; receipt.close();
    if(!receipt.good()) return 4;
    std::printf("PASS pooled-fc pd=%u calls=%u resident_hits=%llu reused=%llu\n",pd,audit?0:rounds,
                (unsigned long long)stats.resident_hits,(unsigned long long)stats.reused);
}
