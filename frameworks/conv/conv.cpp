#include <charconv>
#include <cmath>
#include <cfenv>
#include <limits>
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
using Floats=std::vector<float>;
Floats read_input(const std::string& file,size_t count) {
    std::ifstream in(file,std::ios::binary);
    Floats result(count);
    CHECK(in.read(reinterpret_cast<char*>(result.data()),count*sizeof(float)) && in.peek()==EOF && !in.bad());
    for(float v:result) CHECK(std::isfinite(v) && std::abs(v)<=1e12f);
    return result;
}
void write_output(const char *file,const Floats& values) {
    std::ofstream out(file,std::ios::binary|std::ios::trunc);
    if(!values.empty()) out.write(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(float));
    out.close(); CHECK(out.good());
}
unsigned dimension(const char *text,unsigned bound,unsigned multiple) {
    unsigned v=0;
    const char *end=text+std::strlen(text);
    auto result=std::from_chars(text,end,v);
    CHECK(result.ec==std::errc{} && result.ptr==end && v && v<=bound && !(v%multiple));
    return v;
}
// Quantize one contiguous OIHW filter or the complete NCHW tensor.
// The recorded SD fixture uses round-to-nearest-even on (value*127)/max.
float quantize(const float *src,size_t count,unsigned char *dst) {
    float amax=0;
    for(size_t i=0;i<count;i++) amax=std::max(amax,std::abs(src[i]));
    for(size_t i=0;i<count;i++) {
        float q=amax==0 ? 0 : std::nearbyint(src[i]*127.0f/amax);
        dst[i]=static_cast<int8_t>(std::clamp(q,-127.0f,127.0f));
    }
    return amax;
}
void lower(const Bytes& qx,unsigned c,unsigned h,unsigned width,unsigned start,unsigned rows,Region& x) {
    std::fill_n(x.data(),x.size(),0);
    for(unsigned i=0;i<rows;i++) {
        int y=int((start+i)/width), col=int((start+i)%width);
        for(unsigned ch=0;ch<c;ch++) for(int dy=0;dy<3;dy++) for(int dx=0;dx<3;dx++) {
            int iy=y+dy-1, ix=col+dx-1;
            if(iy>=0 && iy<int(h) && ix>=0 && ix<int(width))
                x.data()[((i*c+ch)*3+dy)*3+dx]=qx[(ch*h+iy)*width+ix];
        }
    }
}
struct Round {uint64_t ns=0, requests=0, reuse=0, hits=0, h2d=0, d2h=0;};
}
int main(int argc,char **argv) {
    if(argc!=4 && argc!=8) return 2;
    const std::string mode=argv[1],rank=argv[2],root=std::string(argv[3])+"/";
    const bool audit=mode=="audit", custom=argc==8;
    if((mode!="single" && mode!="full" && !audit) || (rank!="0" && rank!="1")) return 2;
    constexpr unsigned m=128;
    const unsigned pd=rank=="1";
    unsigned c=320,n=320,h=64,width=64;
    try {
        if(custom) {
            c=dimension(argv[4],320,32); n=dimension(argv[5],320,32);
            h=dimension(argv[6],64,1); width=dimension(argv[7],64,1);
        }
    } catch(Error) {return 2;}
    const unsigned k=c*9,positions=audit?0:mode=="single"?std::min(h*width,m):h*width;
    const unsigned rounds=audit?1:(positions+m-1)/m;
    Floats dots(positions*n),result(positions*n);
    k2rt_buffer_api_v1 b{};
    k2rt_pool_api_v1 pool{};
    k2rt_pool_compute_api_v1 compute{};
    k2rt_context *owner=nullptr;
    k2rt_state_v1 state{};
    k2rt_pool_stats_v1 stats{};
    std::array<Round,32> history{};
    Error error{};
    try {
        get(b,k2rt_buffer_get_api); get(pool,k2rt_pool_get_api); get(compute,k2rt_pool_compute_get_api);
        Region x(m*k),w(n*k,101),y(m*n*4),mx(16,102),mw(16,103),my(16);
        std::array<Region*,6> regions{&x,&w,&y,&mx,&mw,&my};
        CHECK(std::fegetround()==FE_TONEAREST);
        auto activation=read_input(root+"x.f32",c*h*width);
        auto weight=read_input(root+"w.f32",n*k);
        auto bias=read_input(root+"bias.f32",n);
        Bytes qx(activation.size());
        float sx=quantize(activation.data(),activation.size(),qx.data());
        Floats factor(n);
        for(unsigned o=0;o<n;o++) {
            float sw=quantize(weight.data()+o*k,k,w.data()+o*k);
            factor[o]=sx*sw/(127.0f*127.0f);
            CHECK(sx==0 || sw==0 || std::isnormal(factor[o]));
        }
        // Four identical XDNN maxima of 127 give unscaled dot products.
        // Restore the individual output filter scales and bias after D2H.
        const float scale=127;
        for(auto *r:{&mx,&mw}) for(int j=0;j<4;j++) std::memcpy(r->data()+j*4,&scale,4);
        CALL(k2rt_pool_compute_open_kl1(pd,&owner));
        CALL(pool.create(owner,capacity));
        CALL(b.query(owner,&state));
        CHECK(state.pd==pd && state.generation && state.stream && state.allocated_mask==1);
        const auto pinned=w.bytes.size()+2*576,peak=pinned+x.bytes.size()+y.bytes.size()+576;
        const auto uploads=w.bytes.size()+mx.bytes.size()+mw.bytes.size();
        const auto scratch=x.bytes.size()+y.bytes.size()+my.bytes.size();
        for(unsigned r=0;r<rounds;r++) {
            unsigned start=m*r, count=std::min(m,h*width-start);
            lower(qx,c,h,width,start,count,x);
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
                        float actual;
                        std::memcpy(&actual,read.data()+guard+4*(i*n+o),4);
                        CHECK(std::isfinite(actual) && std::abs(actual)<=float(k*127*127) &&
                              actual==std::trunc(actual));
                        if(i>=count) { CHECK(actual==0); continue; }
                        dots[(start+i)*n+o]=actual;
                        result[o*positions+start+i]=actual*factor[o]+bias[o];
                    }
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
    try {
        write_output("dots.f32",dots); write_output("y.f32",result);
    } catch(Error) {return 4;}
    std::ofstream receipt("receipt.json");
    receipt<<"{\"mode\":\""<<mode<<"\",\"profile\":\""<<(custom?"custom":"conv320")<<"\",\"custom\":"<<custom<<",\"pd\":"<<pd
           <<",\"positions\":"<<positions<<",\"input_channels\":"<<c<<",\"height\":"<<h<<",\"width\":"<<width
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
    std::printf("PASS conv pd=%u calls=%u positions=%u filters=%u\n",pd,audit?0:rounds,positions,n);
}
