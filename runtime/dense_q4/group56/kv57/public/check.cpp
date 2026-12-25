// SPDX-License-Identifier: Apache-2.0
// Qualification only. No admission or operator bypass in production.
#include "dense_q4.cpp"
#define main unused_dense55_entry
#include "native55.cpp"
#undef main
#include "fixture.hpp"
#include "images.h"

namespace {
struct Code57 {
    void *mem=nullptr;
    XPUFunc fn=nullptr;
    template<size_t N> void load(const unsigned char (&raw)[N],const char *name){
        constexpr size_t extent=((N+255)/256+1)*256;
        static_assert(extent<=16384 && N>0);
        kv57::Bytes data(extent,0),readback(extent);
        std::memcpy(data.data(),raw,N);
        check(xpu_malloc(&mem,extent),"load");
        check(xpu_memcpy(mem,data.data(),extent,XPU_HOST_TO_DEVICE),"upload code");
        check(xpu_wait(),"code completion");
        check(xpu_memcpy(readback.data(),mem,extent,XPU_DEVICE_TO_HOST),"verify code");
        check(xpu_wait(),"verify code completion");
        require(readback==data,"code mismatch");
        check(xpu_create_cl_func(&fn,uint64_t(uintptr_t(mem)),extent,0,0,0,name,true),"CL binding");
    }
    void release(){check(xpu_free(mem),"release");mem=nullptr;}
    template<class... T> void issue(int cores,T... args)const{
        size_t off=0;
        auto put=[&](auto &x){
            check(xpu_launch_argument_set(&x,sizeof(x),off),"argument");
            off+=sizeof(x);
        };
        (put(args),...);
        require(off==(cores==16?72u:84u),"packed argument extent");
        check(xpu_launch_config(4,cores),"configure");
        check(xpu_launch_async(fn),"submit");
    }
};
}
int main(int argc,char** argv)try{
    using kv57::Case;
    require(argc==3 || argc==4,"--plan INDEX | check BDF INDEX");
    bool plan=argc==3;
    require(!std::strcmp(argv[1],plan?"--plan":"check"),"mode");
    auto index=number(argv[argc-1],0,std::size(kv57::shapes)-1);
    Case f(kv57::shapes[index]);
    uint64_t arena=guarded(f.x.size())+guarded(f.y.size());
    auto print=[&](unsigned launches){
        std::cout<<"{\"index\":"<<index<<",\"s\":"<<f.a.s<<",\"m\":"<<f.a.m<<",\"hk\":"<<f.a.h
                 <<",\"mask_bits\":"<<(f.a.f16?16:32)<<",\"arena_bytes\":"<<arena
                 <<",\"x\":"<<f.x.size()<<",\"y\":"<<f.y.size()<<",\"k_abs16\":"<<f.maxk
                 <<",\"v_abs16\":"<<f.maxv<<",\"launches\":"<<launches
                 <<",\"compute_waits\":"<<(launches?1:0)<<"}\n";
    };
    if(plan){print(0);return 0;}
    for(auto env:{"DENSE54_LIBRARY_REALPATH","DENSE54_XRE_REALPATH","DENSE54_XDNN_REALPATH","DENSE55_K2RT_REALPATH"})
        expect_dso(env);
    require(!on("LD_PRELOAD"),"preload");
    std::lock_guard<std::recursive_mutex> lock(kunlun::runtime_mutex());
    Session s;
    k2rt_dense_config_v1 cfg{0,K2RT_DENSE_Q4_GUARDS,pci(argv[2]),0,arena,f.x.size(),f.y.size()};
    check(s.api.open(&cfg,&s.ctx),"open");
    auto c=s.ctx;
    Code57 scan,reduce;
    check(live(c),"owner");
    scan.load(scan_bin,scan_sym);
    reduce.load(reduce_bin,reduce_sym);
    check(guard_write(c,c->x,f.x.size()),"x guard");
    check(guard_write(c,c->y,f.y.size()),"y guard");
    check(transfer(c,address(c->x),f.x.data(),f.x.size(),kunlun::host_to_device),"upload x");
    check(transfer(c,address(c->y),f.y.data(),f.y.size(),kunlun::host_to_device),"poison");
    auto x=static_cast<unsigned char*>(address(c->x));
    auto y=static_cast<unsigned char*>(address(c->y));
    auto p=y+Case::offset;
    check(live(c),"admission");
    scan.issue(16,x+f.ko,x+f.vo,x+f.mo,p,f.a.s,f.a.m,f.d,f.a.h,f.ks,f.kh,f.vs,f.vh,f.ms,f.a.f16);
    reduce.issue(8,y+Case::peak,p,p+256,0,0,64,p,p+256,-1,-1,p+512,p+768,-1,-1);
    check(kunlun::wait(),"branch");
    check(live(c),"owner");
    check(transfer(c,f.y.data(),y,f.y.size(),kunlun::device_to_host),"outputs");
    kv57::Bytes input(f.x.size());
    check(transfer(c,input.data(),x,input.size(),kunlun::device_to_host),"input");
    check(guard_check(c,c->x,f.x.size()),"x guard");
    check(guard_check(c,c->y,f.y.size()),"y guard");
    reduce.release();scan.release();
    s.close();
    require(input==f.x,"input mismatch");
    if(f.y!=f.expect){
        auto pos=std::mismatch(f.y.begin(),f.y.end(),f.expect.begin()).first-f.y.begin();
        std::cerr<<"incorrect byte "<<pos<<" expected "<<int(f.expect[pos])<<" got "<<int(f.y[pos])<<"\n";
        return 2;
    }
    print(2);
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
