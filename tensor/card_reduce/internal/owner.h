#pragma once
#include "../private.h"
#include "k2rt_buffer.h"
#include <xpu/runtime.h>
#include <xpu/xdnn.h>
#include <algorithm>
#include <cstdlib>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <vector>

extern "C" unsigned char *SHA256(const unsigned char *,size_t,unsigned char *);
namespace card {
namespace api=baidu::xpu::api;
void sha(const void *data,size_t n,uint8_t digest[32]) {
    require(SHA256(static_cast<const unsigned char*>(data),n,digest)==digest,"sha256");
}

static u64 used_pages(unsigned pd) {
#ifdef K2RT_MOCK_REDUCE
    u64 used=mock_used_pages(pd);
#else
    // Same read-only 32-byte query as the independent K200 window monitor.
    struct Query { int32_t kind; uint32_t index; u64 used,total,reserved; };
    static_assert(sizeof(Query)==32);
    Query q{3,pd,0,0,0};
    int fd=open("/dev/xpuctrl",O_RDONLY|O_CLOEXEC);
    require(fd>=0,"control telemetry open");
    constexpr uint32_t code=(2u<<30)|(32u<<16)|(0x8eedceu<<8)|64u;
    int rc=ioctl(fd,code,&q);
    checked(close(fd),"control telemetry close");
    require(rc==0 && q.index==page && q.total==pages,"physical page inventory");
    u64 used=q.used;
#endif
    require(used<=cap/page && pages-used>=leave/page,"HBM headroom");
    return used;
}
static Snapshot discover(unsigned pd,u64 gen) {
    int count=0,current=-1;
    u64 pci=0,model=0;
    checked(xpu_device_count(&count),"PD count");
    require(count==2,"two PD profile");
    checked(xpu_set_device(int(pd)),"select");
    checked(xpu_current_device(&current),"current PD");
    checked(xpu_device_get_attr(&pci,XPUATTR_PCI_ADDRESS,pd),"PCI");
    checked(xpu_device_get_attr(&model,XPUATTR_MODEL,pd),"model");
    require(current==int(pd) && pci==0x100 && model==0,"K200 identity");
    Snapshot s{};
    s.used=used_pages(pd);
    auto &d=s.pd;
    std::snprintf(d.bdf,sizeof d.bdf,"%04x:%02x:%02x.%x",unsigned(pci>>16)&65535,
                  unsigned(pci>>8)&255,unsigned(pci>>3)&31,unsigned(pci)&7);
    d.pd=pd;
    d.sku=K2RT_CARD_K200;
    d.generation=gen;
    d.total_bytes=pages*page;
    d.free_bytes=(pages-s.used)*page;
    d.largest_free=std::min(xb,d.free_bytes);
    return s;
}

// Each Rust buffer owner holds at most 16 disjoint input/output pairs. Its
// private stream and XDNN context stay live until Rust consumes the handle.
struct Group {
    unsigned pd=0;
    u64 generation=0;
    XPUStream stream=nullptr;
    api::Context *ctx=nullptr;
    k2rt_context *handle=nullptr;
    k2rt_reduce_owner_v1 *log=nullptr;
};
static int check(void *p,unsigned pd,u64 gen,u64 stream) noexcept {
    auto &g=*static_cast<Group*>(p);
    int current=-1;
    return g.pd==pd && g.generation==gen && uintptr_t(g.stream)==stream &&
        g.ctx && g.ctx->get_stream()==g.stream && !xpu_current_device(&current) &&
        current==int(pd) ? 0 : K2RT_OWNER;
}
static int allocate(void *p,unsigned,u64 bytes,u64 *addr) noexcept {
    void *ptr=nullptr;
    int rc=xpu_malloc(&ptr,bytes,XPU_MEM_MAIN);
    if(!rc) {
        *addr=uintptr_t(ptr);
        ++static_cast<Group*>(p)->log->allocations;
    }
    return rc;
}
static int release(void *p,unsigned,u64 addr) noexcept {
    int rc=xpu_free(reinterpret_cast<void*>(addr));
    if(!rc) ++static_cast<Group*>(p)->log->frees;
    return rc;
}
static int upload(void *p,u64 addr,const void *src,u64 n) noexcept {
    int rc=xpu_memcpy(reinterpret_cast<void*>(addr),src,n,XPU_HOST_TO_DEVICE);
    if(!rc) static_cast<Group*>(p)->log->h2d_bytes+=n;
    return rc;
}
static int wait(void*,unsigned channel) noexcept {
    return channel==K2RT_UPLOAD ? xpu_wait(nullptr) : K2RT_BUSY;
}
static int download(void *p,u64 addr,void *dst,u64 n) noexcept {
    int rc=xpu_memcpy(dst,reinterpret_cast<void*>(addr),n,XPU_DEVICE_TO_HOST);
    if(!rc) rc=xpu_wait(nullptr);
    if(!rc) static_cast<Group*>(p)->log->d2h_bytes+=n;
    return rc;
}
static int destroy(void *p) noexcept {
    auto &g=*static_cast<Group*>(p);
    try { if(g.ctx) api::destroy_context(g.ctx); }
    catch(...) { return K2RT_RELEASE; }
    return g.stream ? xpu_stream_destroy(g.stream) : 0;
}
static void configure(Group &g,k2rt_buffer_api_v1 &b,k2rt_reduce_owner_v1 &log,u64 gen) {
    g.pd=log.pd;
    g.log=&log;
    g.generation=gen;
    checked(xpu_stream_create(&g.stream),"create stream");
    require(g.stream,"nonzero stream");
    g.ctx=api::create_context();
    require(g.ctx,"XDNN context");
    g.ctx->set_stream(g.stream,false);
    checked(g.ctx->set_ncluster(1),"set cluster");
    checked(g.ctx->set_nsdnn(4),"set sdnn");
    require(g.ctx->dev().type()==api::kXPU1 && g.ctx->ncluster()==1 &&
            g.ctx->nsdnn()==4,"XDNN geometry");
    k2rt_backend_v1 backend{1,sizeof backend,g.pd,0,gen,uintptr_t(g.stream),&g,
                             check,allocate,release,upload,nullptr,nullptr,wait,download,destroy};
    checked(b.open(&backend,&g.handle),"open buffer owner");
}
struct Buffer { u64 id=0,base=0,size=0; };
struct Session {
    k2rt_buffer_api_v1 b{};
    std::array<Group,4> groups{};
    std::array<Buffer,128> buffers{};
    unsigned live=0;
    bool uncertain=false;
    void reserve(unsigned index,u64 size) {
        auto &g=groups[index/32];
        auto &v=buffers[index];
        v.size=size;
        checked(b.alloc(g.handle,size,&v.id),"reserve");
        checked(b.view(g.handle,v.id,0,size,&v.base),"view");
        for(unsigned i=0;i<index;i++) {
            const auto &prev=buffers[i];
            // A broken allocator could give two owners the same grant.
            // Never attempt either free if provenance has become uncertain.
            if(v.base<prev.base+prev.size && prev.base<v.base+size) {
                uncertain=true;
                throw Error{"overlapping allocator grants",K2RT_OWNER};
            }
        }
    }
    void copy(unsigned index,float *data,bool up) {
        auto &v=buffers[index];
        auto h=groups[index/32].handle;
        for(u64 off=0;off<v.size;) {
            u64 part=std::min<u64>(4<<20,v.size-off);
            uncertain=true;
            if(up) checked(b.upload(h,v.id,off,data+off/4,part),"buffer upload");
            else checked(b.download(h,v.id,off,data+off/4,part),"buffer download");
            uncertain=false;
            off+=part;
        }
    }
    void run(unsigned i,k2rt_reduce_owner_v1 &log,Program program,k2rt_reduce_edge_v1 &edge) {
        auto &g=groups[i/16];
        u64 x=0,y=0,z=0;
        checked(b.view(g.handle,buffers[2*i].id,guard,payload,&x),"X borrow");
        checked(b.view(g.handle,buffers[2*i+1].id,guard,side*4,&y),"Y borrow");
        if(program.affine) {
            checked(b.view(g.handle,buffers[2*i+1].id,yb+guard,side*4,&z),"Z borrow");
            require(z==y+yb,"separate guarded outputs");
        }
        const u64 h2d=log.h2d_bytes,d2h=log.d2h_bytes;
        std::vector<int64_t> shape{side,side},axis{1};
        if(!i) log.first_submit_ns=now();
        uncertain=true;
        checked(api::reduce_sum<float>(g.ctx,reinterpret_cast<const float*>(x),
                   reinterpret_cast<float*>(y),shape,axis),"reduce_sum");
        require(g.ctx->get_stream()==g.stream,"stream after submit");
        checked(xpu_wait(g.stream),"reduce wait");
        uncertain=false;
        log.last_wait_ns=now();
        ++log.launches;
        if(program.affine) {
            edge.reduce_wait_ns=log.last_wait_ns;
            edge.scale_submit_ns=now();
            uncertain=true;
            checked(api::scale<float>(g.ctx,reinterpret_cast<const float*>(y),
                    reinterpret_cast<float*>(z),side,true,program.scale,program.bias),"scale");
            require(g.ctx->get_stream()==g.stream,"stream after scale");
            checked(xpu_wait(g.stream),"scale wait");
            uncertain=false;
            edge.scale_wait_ns=log.last_wait_ns=now();
            ++log.launches;
            edge.inter_node_h2d_bytes=log.h2d_bytes-h2d;
            edge.inter_node_d2h_bytes=log.d2h_bytes-d2h;
        }
    }
    bool finish() noexcept {
        bool ok=true;
        while(live) {
            auto &g=groups[--live];
            k2rt_state_v1 s{};
            if(g.handle) {
                int rc=b.close(&g.handle,&s);
                if(rc || g.handle || !s.consumed || s.release_error || s.allocated_mask) {
                    std::fprintf(stderr,"close rc=%d release=%d mask=%u\n",rc,s.release_error,s.release_mask);
                    ok=false;
                }
            } else if(destroy(&g)) ok=false;
        }
        return ok;
    }
};
static void guards(float *p,u64 n,unsigned id,bool init,k2rt_reduce_owner_v1 &log) {
    for(unsigned end=0;end<2;end++) {
        unsigned char *q=reinterpret_cast<unsigned char*>(p)+(end?n-guard:0);
        for(unsigned j=0;j<guard;j++) {
            auto v=static_cast<unsigned char>(0xa3+17*id+83*end+5*j);
            if(init) q[j]=v;
            else require(q[j]==v,"guard byte");
        }
        if(!init) log.guard_bytes_checked+=guard;
    }
}
}
