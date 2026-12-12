#include "int8_fc.h"
#include <xpu/runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace xdnn = baidu::xpu::api;
using Clock = std::chrono::steady_clock;
constexpr size_t guard=256;

static void require(bool ok, const char *site) {
    if (!ok) { std::fprintf(stderr,"failed %s\n",site); std::fflush(nullptr); std::_Exit(3); }
}
static void sdk(int rc,const char *site) {
    if (rc) { std::fprintf(stderr,"%s rc=%d\n",site,rc); std::fflush(nullptr); std::_Exit(4); }
}
struct Region {
    std::vector<unsigned char> host;
    unsigned char *base=nullptr;
    explicit Region(size_t n):host(n+2*guard,0xa5) {}
    unsigned char *payload() { return base+guard; }
    size_t size() const { return host.size()-2*guard; }
    void open() {
        void *ptr=nullptr;
        sdk(xpu_malloc(&ptr,host.size(),XPU_MEM_MAIN),"allocate");
        require(ptr && reinterpret_cast<uintptr_t>(ptr)%64==0,"address");
        base=static_cast<unsigned char*>(ptr);
        sdk(xpu_memcpy(base,host.data(),host.size(),XPU_HOST_TO_DEVICE),"upload");
    }
    void check(bool readonly) {
        std::vector<unsigned char> out(host.size());
        sdk(xpu_memcpy(out.data(),base,out.size(),XPU_DEVICE_TO_HOST),"read");
        sdk(xpu_wait(nullptr),"read wait");
        require(std::equal(out.begin(),out.begin()+guard,host.begin()) &&
                std::equal(out.end()-guard,out.end(),host.end()-guard),"guards");
        if (readonly) require(out==host,"input changed");
        else host.swap(out);
    }
    void close() { sdk(xpu_free(base),"free"); base=nullptr; }
};
static int av(int row,int j) { return ((row%29+3)*(j%64+5)+j%13)%25-12; }
static int wv(int row,int j) { return ((row%31+7)*(j%64+11)+j%17)%23-11; }
static int64_t ns(Clock::duration d) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();
}
int main(int argc,char **argv) {
    if (argc!=4) return 2;
    const std::string mode=argv[1], which=argv[2], profile=argv[3];
    if ((mode!="run" && mode!="audit" && mode!="barrier") || (which!="0" && which!="1")) return 2;
    int m=0,n=0,k=0;
    if (profile=="small") { m=32; n=128; k=128; }
    else if (profile=="medium") { m=128; n=1024; k=1024; }
    else if (profile=="large") { m=1024; n=4096; k=4096; }
    else return 2;
    const int pd=which=="0"?0:1;
    sdk(xpu_set_device(pd),"select");
    int current=-1;
    uint64_t pci=0,model=0;
    sdk(xpu_current_device(&current),"current");
    sdk(xpu_device_get_attr(&pci,XPUATTR_PCI_ADDRESS,pd),"pci");
    sdk(xpu_device_get_attr(&model,XPUATTR_MODEL,pd),"model");
    require(current==pd && pci==0x100 && model==0,"identity");
    auto *ctx=xdnn::create_context();
    require(ctx,"context");
    ctx->set_stream(nullptr);
    sdk(ctx->set_ncluster(1),"ncluster");
    sdk(ctx->set_nsdnn(4),"nsdnn");
    const int scale_words=ctx->max_ptr_size();
    require(scale_words==4,"scale extent");
    Region a(size_t(m)*k),w(size_t(n)*k),y(size_t(m)*n*4);
    Region mx(scale_words*4),mw(scale_words*4),my(scale_words*4);
    for (int i=0;i<m;i++) for (int j=0;j<k;j++) a.host[guard+size_t(i)*k+j]=static_cast<unsigned char>(av(i,j));
    for (int i=0;i<n;i++) for (int j=0;j<k;j++) w.host[guard+size_t(i)*k+j]=static_cast<unsigned char>(wv(i,j));
    for (Region *r:{&mx,&mw,&my}) for (int i=0;i<scale_words;i++) {
        const float value=r==&my?0.0f:127.0f;
        std::memcpy(&r->host[guard+i*4],&value,4);
    }
    for (auto *r:{&a,&w,&y,&mx,&mw,&my}) r->open();
    sdk(xpu_wait(nullptr),"upload wait");
    if (mode=="barrier") {
        std::puts("READY"); std::fflush(stdout);
        require(std::getchar()=='G',"start");
    }
    std::vector<int64_t> submit,elapsed;
    const int rounds=mode=="audit"?0:profile=="small"?1:6;
    for (int round=0;round<rounds;round++) {
        auto start=Clock::now();
        sdk(k2rt_xdnn_fc_i8(ctx,m,n,k,reinterpret_cast<int8_t*>(a.payload()),
            reinterpret_cast<int8_t*>(w.payload()),reinterpret_cast<float*>(y.payload()),
            reinterpret_cast<float*>(mx.payload()),reinterpret_cast<float*>(mw.payload()),
            reinterpret_cast<float*>(my.payload())),"fc");
        auto dispatched=Clock::now();
        sdk(xpu_wait(nullptr),"fc wait");
        auto end=Clock::now();
        submit.push_back(ns(dispatched-start)); elapsed.push_back(ns(end-start));
    }
    if (mode=="barrier") { std::puts("DONE"); std::fflush(stdout); }
    for (Region *r:{&a,&w,&y,&mx,&mw,&my}) r->check(rounds==0 || (r!=&my && r!=&y));
    for (auto *r:{&my,&mw,&mx,&y,&w,&a}) r->close();
    xdnn::destroy_context(ctx);
    if (rounds) {
        int reference[29][31]={};
        for (int i=0;i<29;i++) for (int o=0;o<31;o++)
            for (int j=0;j<k;j++) reference[i][o]+=av(i,j)*wv(o,j);
        for (int i=0;i<m;i++) for (int o=0;o<n;o++) {
            float actual;
            std::memcpy(&actual,&y.host[guard+4*(size_t(i)*n+o)],4);
            if (actual!=float(reference[i%29][o%31])) {
                std::fprintf(stderr,"mismatch row=%d col=%d ref=%d got=%.9g\n",i,o,reference[i%29][o%31],actual);
                return 5;
            }
        }
        std::ofstream output("y.bin",std::ios::binary);
        output.write(reinterpret_cast<char*>(y.host.data()+guard),y.size());
        output.close();
        require(output.good(),"write result");
    }
    std::printf("pd,m,n,k,round,submit_ns,through_wait_ns\n");
    for (int i=0;i<rounds;i++)
        std::printf("%d,%d,%d,%d,%d,%lld,%lld\n",pd,m,n,k,i,
            (long long)submit[i],(long long)elapsed[i]);
    std::printf("PASS pd=%d rounds=%d allocations=6 frees=6 guards=12\n",pd,rounds);
}
