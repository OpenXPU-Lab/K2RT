// CPU oracle + checked numerical admission for the device sampler. "validate"
// calls only the public validator and never opens a device or vendor context.
#include <xpu/xdnn.h>
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "k2rt_pointwise.h"
#define K2RT_SD_SCRATCH_BYTES (16ull<<20)
#include "arena_adapter.h"
namespace sdk=baidu::xpu::api;
static void check(int rc,const char *where) {
    if(rc)throw std::runtime_error(std::string(where)+" status="+std::to_string(rc));
}
template<typename T> struct Buffer {
    size_t bytes;
    T *p;
    explicit Buffer(size_t n):bytes(n*sizeof(T)),p(static_cast<T*>(scratch.take(bytes))){}
    ~Buffer(){scratch.put(p,bytes);}
    Buffer(const Buffer&)=delete;
};
using Buf=Buffer<float>;
#include "device_sampler.h"
static void controls() {
    k2rt_pointwise_api_v1 api{};
    uint32_t written=0; k2rt_request r{1,0,0,0,sizeof api};
    check(k2rt_pointwise_get_api(&r,&api,&written),"API");
    if(written!=sizeof api)throw std::runtime_error("API size");
    k2rt_pw_slot_v1 slots[]={{4096,16,K2RT_PW_F32,1},{8192,16,K2RT_PW_F32,0}};
    k2rt_pw_op_v1 op{K2RT_PW_SCALE,1,0,0,2,0};
    auto valid=[&](){return api.validate(4,slots,2,&op,1);};
    check(valid(),"valid multiply");
    slots[1].device_address=4104;
    if(valid()!=K2RT_INVALID)throw std::runtime_error("alias");
    slots[1].device_address=8192; slots[0].initialized=0;
    if(valid()!=K2RT_INVALID)throw std::runtime_error("use before write");
    slots[0].initialized=1; op.dst=0;
    if(valid()!=K2RT_INVALID)throw std::runtime_error("input overwritten");
    op.dst=1; op.opcode=17;
    if(valid()!=K2RT_UNSUPPORTED)throw std::runtime_error("unknown op");
    op.opcode=K2RT_PW_CAST;
    op.scalar=0;
    if(valid()!=K2RT_UNSUPPORTED)throw std::runtime_error("dtype");
    op.opcode=K2RT_PW_SCALE; slots[1].device_address=UINT64_MAX-3;
    if(valid()!=K2RT_INVALID)throw std::runtime_error("overflow");
    std::puts("validated plan and rejected overlapping or wrapped ranges, uninitialized input, alias and dtype");
}
static float sample(uint32_t i,uint32_t salt) {
    uint32_t u=(i^salt)*2654435761u;
    u=(u^(u>>13))*2246822519u;
    return (int32_t(u>>8)-8388608)*0x1p-21f;
}
struct Metrics {
    size_t changed=0;
    double max_abs=0;
    void compare(float actual,float ref) {
        if(!std::isfinite(actual))throw std::runtime_error("nonfinite");
        changed+=std::memcmp(&actual,&ref,4)!=0;
        max_abs=std::max(max_abs,double(std::abs(actual-ref)));
    }
};
static bool compare_sampler(sdk::Context *context,const char *schedule) {
    constexpr size_t n=4*64*64;
    std::vector<float> state(n),expected(n),actual(n),converted(n),eps(2*n);
    for(size_t j=0;j<n;++j)state[j]=sample(j,42251);
    std::ifstream f(schedule);
    float sigma,next,inv,t;
    unsigned steps=0; bool pass=true;
    Buf model_input(n),branches(2*n);
    DeviceSampler sampler(context,state);
    while(f>>sigma>>next>>inv>>t) {
        if(++steps>20 || !(sigma>next && next>=0 && inv>0 && inv<=1))throw std::runtime_error("schedule");
        for(size_t j=0;j<2*n;++j)eps[j]=sample(j,steps*104729);
        check(xpu_memcpy(branches.p,eps.data(),n*8,XPU_HOST_TO_DEVICE),"test epsilon upload");
        sampler.normalize(inv,model_input.p);
        check(xpu_wait(),"normalization");
        check(xpu_memcpy(converted.data(),model_input.p,n*4,XPU_DEVICE_TO_HOST),"inspect normalization");
        sampler.update(branches.p,sigma,next-sigma);
        sampler.read(actual);
        Metrics normalization,update;
        for(size_t j=0;j<n;++j){
            float x=state[j],den_u=x-sigma*eps[j],den_c=x-sigma*eps[n+j];
            float guided=den_u+7.5f*(den_c-den_u);
            float d=(x-guided)/sigma;
            expected[j]=x+d*(next-sigma);
            normalization.compare(converted[j],_cvtsh_ss(_cvtss_sh(x*inv,0)));
            update.compare(actual[j],expected[j]);
        }
        std::printf("step=%u norm_changed=%zu norm_max=%.9g update_changed=%zu update_max=%.9g\n",
                    steps,normalization.changed,normalization.max_abs,update.changed,update.max_abs);
        pass&=!(normalization.changed || update.changed);
        // Isolate the current step from previously accumulated disagreement.
        state=actual;
    }
    if(steps!=20 || !f.eof())throw std::runtime_error("20 steps required");
    sampler.report();return pass;
}
int main(int argc,char **argv) {
    try {
        controls();
        if(argc==2 && std::string(argv[1])=="validate")return 0;
        if(argc!=3 || std::string(argv[1])!="pd0")throw std::runtime_error("expected validate or pd0 schedule.tsv");
        check(xpu_set_device(0),"select PD0");
        sdk::Context *context=sdk::create_context();
        if(!context)throw std::runtime_error("XDNN context");
        context->set_stream(nullptr);
        bool pass=compare_sampler(context,argv[2]);
        check(xpu_wait(),"final proof"); scratch.clear(); sdk::destroy_context(context);
        return pass?0:3;
    }catch(const std::exception& e){std::fprintf(stderr,"sampler gate %s\n",e.what());return 1;}
}
