// Mock-only executable. The compile script never links this file into an SDK DSO.
#ifndef K2RT_RESIDENT_MOCK
#error Only the CPU test target may build this check.
#endif
#include "pack.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <immintrin.h>
#include <thread>

using namespace k2rt::w8_resident;
using Half=uint16_t;
static Half narrow(float v){return _cvtss_sh(v,0);}
static float widen(Half v){return _cvtsh_ss(v);}
static float rounded(float v){return widen(narrow(v));}
template<class T,class F>static void get(T &a,F query) {
    k2rt_request r{1,0,0,0,sizeof(T)};
    uint32_t size=0;
    assert(query(&r,&a,&size)==0 && size==sizeof(T) && a.major==1 && !a.minor);
}
static float factor(unsigned j){return (1+(j%4))*.25f;}
static int sign(unsigned j){return j%5==0 ? -1 : 1;}
static unsigned column(unsigned j,unsigned width){return (17*j+j/73+5)%width;}

// Independent sparse projection oracle for the mock's global factor of one.
// Both conversions are required: the SDK FC result is already half before
// channel correction, and the corrected result must be rounded again.
static std::vector<float> oracle_fc(const std::vector<float>& input,unsigned width,
                                    unsigned rows,unsigned n) {
    std::vector<float> result(rows*n);
    for(unsigned i=0;i<rows;++i)for(unsigned j=0;j<n;++j) {
        // Match the reference dot accumulator initialized to +0. For a
        // negative zero product, omitting this addition changes its sign.
        float v=0.f+input[i*width+column(j,width)]*(sign(j)*127);
        result[i*n+j]=rounded(rounded(v*(1.f/127))*factor(j));
    }
    return result;
}
struct Ref {
    std::vector<Half> ffn,res,norm,projected;
    std::vector<float> sums;
    unsigned rounded_variance=0,outside_eps=0,unrounded_numerator=0,bypass=0;
};
static Ref oracle(Shape s,const std::vector<Half> &hx,const std::vector<Half>& hr,
                  const std::vector<Half> &g) {
    const unsigned m=s.rows,k=s.width,n=s.inner,q=s.output;
    std::vector<float> input(hx.size());
    std::transform(hx.begin(),hx.end(),input.begin(),widen);
    const auto pair=oracle_fc(input,k,m,2*n);
    std::vector<float> hidden(m*n);
    for(unsigned i=0;i<m;++i)for(unsigned j=0;j<n;++j) {
        const float gate_value=pair[2*i*n+j], up=pair[2*i*n+j+n];
        const float silu=rounded(gate_value/(1.f+std::exp(-gate_value)));
        hidden[i*n+j]=rounded(silu*up);
    }
    auto f=oracle_fc(hidden,n,m,k);
    Ref r;
    r.sums.resize(m*k);
    r.ffn.resize(m*k);r.res.resize(m*k);r.norm.resize(m*k);
    std::vector<float> norm(m*k);
    for(unsigned i=0;i<m;++i){
        float variance=0,from_half=0;
        for(unsigned lane=0;lane<8;++lane) {
            float part=0,low=0;
            for(unsigned j=lane;j<k;j+=8){
                const auto p=i*k+j;
                r.ffn[p]=narrow(f[p]);
                const float full=f[p]+widen(hr[p]);
                r.sums[p]=full;
                r.res[p]=narrow(full);
                part+=full*full;
                low+=rounded(full)*rounded(full);
            }
            variance+=part;from_half+=low;
        }
        const auto inv=1.f/std::sqrt(variance/k+s.epsilon);
        const auto bad_inv=1.f/std::sqrt(from_half/k+s.epsilon);
        const auto bad_eps=1.f/(std::sqrt(variance/k)+s.epsilon);
        for(unsigned j=0;j<k;++j){
            const auto p=i*k+j;
            const float v=widen(r.res[p]),gamma_value=widen(g[j]);
            norm[p]=rounded(v*inv*gamma_value);
            const Half h=r.norm[p]=narrow(norm[p]);
            r.rounded_variance+=(h!=narrow(v*bad_inv*gamma_value));
            r.outside_eps+=(h!=narrow(v*bad_eps*gamma_value));
            r.unrounded_numerator+=(h!=narrow(r.sums[p]*inv*gamma_value));
        }
    }
    const auto y=oracle_fc(norm,k,m,q);
    const auto skipped=oracle_fc(f,k,m,q);
    for(unsigned i=0;i<m*q;++i){
        r.projected.push_back(narrow(y[i]));
        r.bypass+=narrow(y[i])!=narrow(skipped[i]);
    }
    return r;
}

int main(int argc,char**argv){
    const unsigned m=argc>1?unsigned(std::atoi(argv[1])):1;
    const Shape s{m,2048,6144,2560,1.e-6f}; // explicit synthetic epsilon
    const unsigned k=s.width,n=s.inner,q=s.output;
    Sizes bytes{};
    assert(!sizes(s,bytes));
    { Sizes t{};
      for(Shape bad: {Shape{0,k,n,q,1e-6f},Shape{65,k,n,q,1e-6f},
            Shape{1,1984,n,q,1e-6f},Shape{1,k,n,q+1,1e-6f},
            Shape{1,k,n,q,0.f},Shape{1,65536,65536,256,1e-6f}})
        assert(sizes(bad,t)==K2RT_INVALID);
      Packed packed;
      int8_t w[4096]{};float mx[64]{};
      assert(pack(64,64,w,4096,mx,63,packed)==K2RT_INVALID);
      assert(pack(64,64,w,4095,mx,64,packed)==K2RT_INVALID);
      w[0]=-128;
      assert(pack(64,64,w,4096,mx,64,packed)==K2RT_INVALID);
      w[0]=0;mx[0]=std::numeric_limits<float>::infinity();
      assert(pack(64,64,w,4096,mx,64,packed)==K2RT_INVALID);
    }
    k2rt_context *ctx=nullptr;
    k2rt_pool_api_v1 pool{};k2rt_tensor_pool_api_v1 api{};k2rt_buffer_api_v1 buf{};
    get(pool,k2rt_pool_get_api);get(api,k2rt_tensor_pool_get_api);get(buf,k2rt_buffer_get_api);
    assert(!k2rt_pool_compute_open_kl1(1,&ctx));
    assert(!pool.create(ctx,128ull<<20));
    if(argc>2 && !std::strcmp(argv[2],"no-extension")) {
        k2rt_tensor_pool_op_v1 job{};
        job.op=K2RT_TENSOR_ADD_F16_F32;
        job.shape[0]=m;job.shape[1]=k;
        k2rt_batch_metrics_v1 metric{};
        assert(api.run(ctx,&job,1,&metric)==K2RT_UNSUPPORTED && !pending);
        k2rt_state_v1 state{};
        assert(!buf.close(&ctx,&state) && !ctx);
        std::puts("MOCK_DEFAULT_REJECT");
        return 0;
    }
    Bindings v{};
    auto store=[&](Slot slot,const auto &data){
        assert(immutable(slot) && bytes[slot]==data.size()*sizeof(data[0]));
        assert(!pool.acquire(ctx,bytes[slot],256,slot+1,data.data(),&v[slot]));
    };
    auto matrix=[&](Slot slot,Slot scale,unsigned rows,unsigned width) {
        std::vector<int8_t> w(rows*width);
        std::vector<float> mx(rows);
        for(unsigned i=0;i<rows;++i) {
            w[i*width+column(i,width)]=sign(i)*127;
            mx[i]=factor(i);
        }
        Packed p;
        assert(!pack(rows,width,w.data(),w.size(),mx.data(),mx.size(),p));
        assert(std::equal(w.begin(),w.end(),p.matrix.begin()));
        store(slot,p.matrix);store(scale,p.factors);
    };
    matrix(gate,gate_max,2*n,k);matrix(down,down_max,k,n);matrix(projection,projection_max,q,k);
    store(constants,mlp_constants(s));
    std::vector<Half> wnorm(k),hx(m*k),hr(m*k);
    for(unsigned i=0;i<k;++i)wnorm[i]=narrow((8+(i%5))*.125f);
    store(k2rt::w8_resident::gamma,wnorm);
    for(unsigned i=0;i<m*k;++i) {
        hx[i]=narrow((int((11*i)%41)-20)*.09375f+.0625f);
        hr[i]=narrow((int((7*i)%43)-21)*.0031f);
    }
    for(unsigned j=x;j<slot_count;++j)
        assert(!pool.acquire(ctx,bytes[j],256,0,nullptr,&v[j]));
    auto stats=[&](){k2rt_pool_stats_v1 st{};assert(!pool.stats(ctx,&st));return st;};
    Graph g{};
    assert(!build(s,v,g));
    auto reject=[&](Graph bad,int status=K2RT_INVALID){
        k2rt_batch_metrics_v1 metric{45,46,47,48};
        assert(api.run(ctx,bad.data(),bad.size(),&metric)==status);
        assert(metric.launches==45 && metric.waits==46 && metric.submit_ns==47 && metric.wait_ns==48);
        assert(!pending);
    };
    // Prevalidation must reject the entire batch, including a malformed final node.
    reject(g);
    assert(!api.upload(ctx,&v[x],0,hx.data(),bytes[x]));
    assert(!api.upload(ctx,&v[residual_in],0,hr.data(),bytes[residual_in]/2));
    reject(g);
    assert(!api.upload(ctx,&v[residual_in],bytes[residual_in]/2,hr.data()+hr.size()/2,
                       bytes[residual_in]/2));
    auto bad=g;
    bad[3].offsets[0]=256;reject(bad);
    bad=g;bad[3].leases[1].generation++;reject(bad,K2RT_OWNER);
    bad=g;bad[2].leases[5]=v[normalized];reject(bad);
    bad=g;bad[2].leases[5]=v[rms_tmp];reject(bad);
    bad=g;bad[2].leases[5].pd=0;reject(bad,K2RT_OWNER);
    bad=g;bad[2].leases[1]=v[residual_in];reject(bad);
    bad=g;bad[2].leases[6]=v[add_tmp];reject(bad);
    bad=g;bad[2].params[0]=std::numeric_limits<float>::quiet_NaN();reject(bad);
    bad=g;bad[2].shape[1]=1984;reject(bad);
    bad=g;bad[2].params[1]=-0.f;reject(bad);
    bad=g;bad[1].leases[7]=v[normalized];reject(bad);
    bad=g;bad[1].leases[0]=v[residual_out];reject(bad);
    bad=g;bad[3].op=36;reject(bad,K2RT_UNSUPPORTED);
    auto swapped=v;
    swapped[normalized]=swapped[ffn];
    assert(build(s,swapped,bad)==K2RT_INVALID);
    std::thread stranger([&]{
        k2rt_batch_metrics_v1 metric{};
        assert(api.run(ctx,g.data(),g.size(),&metric)==K2RT_OWNER);
    });
    stranger.join();
    const auto initial=stats();
    assert(!initial.d2h_bytes);
    Ref last{};
    for(unsigned pass=0;pass<2;++pass) {
        if(pass)std::swap(v[residual_in],v[residual_out]);
        assert(!build(s,v,g));
        auto before=stats();
        k2rt_batch_metrics_v1 metric{};
        int rc=api.run(ctx,g.data(),g.size(),&metric);
        if(std::getenv("K2RT_MOCK_FAIL")) {
            assert(rc && !metric.launches && !metric.waits);
            k2rt_state_v1 state{};
            assert(!buf.query(ctx,&state) && state.failed && state.channel==K2RT_STREAM);
            std::vector<Half> sink(m*q,0x3555);
            assert(pool.download(ctx,&v[projected],0,sink.data(),bytes[projected])!=0);
            assert(std::all_of(sink.begin(),sink.end(),[](Half h){return h==0x3555;}));
            assert(buf.close(&ctx,&state)==K2RT_BUSY && ctx);
            std::printf("MOCK_UNPUBLISHED error=%d accepted=%u ambiguous=%u\n",rc,state.accepted,state.ambiguous);
            return 0;
        }
        assert(!rc && metric.launches==4 && metric.waits==1 && !pending);
        auto after=stats();
        assert(after.h2d_bytes==initial.h2d_bytes && after.d2h_bytes==before.d2h_bytes &&
               after.requests==initial.requests && after.peak_bytes==initial.peak_bytes);
        // Read only after all four nodes completed. The extra reads are diagnostic.
        auto ref=oracle(s,hx,hr,wnorm);
        auto verify=[&](Slot slot,const auto& expected){
            auto observed=expected;
            std::fill(observed.begin(),observed.end(),0);
            assert(!pool.download(ctx,&v[slot],0,observed.data(),bytes[slot]));
            if(std::memcmp(observed.data(),expected.data(),bytes[slot])) {
                for(size_t j=0;j<expected.size();++j)if(std::memcmp(&observed[j],&expected[j],sizeof(expected[j]))){
                    std::fprintf(stderr,"slot=%u pass=%u at=%zu got=%g expected=%g\n",slot,pass,j,
                                 double(observed[j]),double(expected[j]));
                    break;
                }
                std::abort();
            }
        };
        verify(ffn,ref.ffn);verify(sum,ref.sums);
        verify(residual_out,ref.res);verify(normalized,ref.norm);
        verify(projected,ref.projected);
        hr=ref.res;
        assert(ref.rounded_variance && ref.outside_eps && ref.unrounded_numerator && ref.bypass);
        std::printf("MOCK_CHAIN m=%u pass=%u nodes=%u waits=%u graph_h2d=0 graph_d2h=0 "
                    "initial_h2d=%lu peak=%lu diagnostic_read=%lu bad_variance=%u bad_eps=%u "
                    "bad_numerator=%u skip_rms=%u\n",m,pass,metric.launches,metric.waits,
                    initial.h2d_bytes,after.peak_bytes,stats().d2h_bytes-after.d2h_bytes,
                    ref.rounded_variance,ref.outside_eps,ref.unrounded_numerator,ref.bypass);
        if(pass)last=std::move(ref);
    }
    // Fresh leases ensure neither output could have become readable through
    // a prior submission. Both results must feed the next node in this batch.
    for(auto slot:{residual_out,normalized}) {
        assert(!pool.release(ctx,&v[slot]));
        assert(!pool.acquire(ctx,bytes[slot],256,0,nullptr,&v[slot]));
    }
    assert(!build(s,v,g));
    k2rt_tensor_pool_op_v1 branch[]={g[2],g[1]};
    branch[1].leases[0]=v[residual_out];
    branch[1].leases[1]=v[normalized];
    k2rt_batch_metrics_v1 metrics{};
    assert(!api.run(ctx,branch,2,&metrics) && metrics.launches==2 && metrics.waits==1);
    std::vector<float> combined(m*k);
    assert(!pool.download(ctx,&v[sum],0,combined.data(),bytes[sum]));
    for(unsigned i=0;i<m*k;++i)
        assert(combined[i]==widen(last.res[i])+widen(last.norm[i]));
    std::puts("MOCK_DUAL_CONSUMER_PASS");
    for(auto &l:v)assert(!pool.release(ctx,&l));
    k2rt_state_v1 state{};
    assert(!buf.close(&ctx,&state) && !ctx);
    std::puts("MOCK_RESIDENT_PASS");
}
