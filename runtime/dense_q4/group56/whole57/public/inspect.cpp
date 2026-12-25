// SPDX-License-Identifier: Apache-2.0
#include "dense_q4.cpp"
#define main unused_dense55_entry
#include "native55.cpp"
#undef main
#include "fixture.hpp"
namespace {
bool env57(const char *name,const char *value){
    auto v=std::getenv(name);return v && !std::strcmp(v,value);
}
}
int main(int argc,char**argv)try{
    const bool plan=argc==3;
    require(plan||argc==6,"--plan INDEX | check BDF INDEX clean|dirty OUTPUT.f32");
    require(!std::strcmp(argv[1],plan?"--plan":"check"),"mode");
    const auto index=number(argv[plan?2:3],0,11);
    const int sizes[]={1,64,128,129,512,1024};
    const int m=sizes[index/2],hm=!(index%2),h=16,hk=2,d=128,s=m>512?1024:512;
    const int b=hm?2:4;
    using namespace kv57;
    using T=kunlun::InputType;
    Case f({s,m,hk,hm,0},true);
    const bool dirty=!plan && !std::strcmp(argv[4],"dirty");
    require(plan||dirty||!std::strcmp(argv[4],"clean"),"input");
    const size_t qo=(f.x.size()+511)/256*256,qb=2*m*h*d,yb=2*qb;
    f.x.resize(qo+qb,0);
    auto put=[&](size_t off,uint16_t val){std::memcpy(f.x.data()+off,&val,2);};
    for(unsigned j=0;j<qb/2;j++)put(qo+j*2,0x2c00u+(j*17)%2000+((j%3)?32768:0));
    // The final query alone sees a large key and value in the last slot.
    // Child masks cannot independently reconstruct the intended whole scale.
    if(m>1)std::memset(f.x.data()+f.mo+f.ms*(m-1)+b*(s-1),0,b);
    uint32_t kmax=0,vmax=0;
    for(int i=0;i<s;++i)for(int j=0;j<d*hk;++j){
        const bool extra=m>1 && i==s-1,seen=i<17||extra;
        uint16_t k=extra?0x3c00u:0x2a00u+(i*23+j*7)%2500;
        uint16_t v=extra?0x4000u:0x2e00u+(i*3+j*5)%2000;
        if(!seen){k=dirty?0x5000:0;v=dirty?0x5400:0;}
        if(seen){kmax=std::max(kmax,uint32_t(k));vmax=std::max(vmax,uint32_t(v));}
        put(f.ko+i*f.ks+j*2,k+(((i+j)%2)?32768:0));
        put(f.vo+i*f.vs+j*2,v+((j%5)?32768:0));
    }
    kunlun::Flash4Layout a{};
    a.q={{d,m,h,1},{2,2*d*h,2*d,2*d*h*m},T::f16};
    a.k={{d,s,hk,1},{2,2*d*hk,2*d,2*d*hk*s},T::f16};a.v=a.k;
    a.y={{d,h,m,1},{4,4*d,4*d*h,4*d*h*m},T::f32};
    a.mask={{s,m,1,1},{b,b*s,b*s*m,b*s*m},hm?T::f16:T::f32};
    a.has_mask=true;a.scale=1/std::sqrt(float(d));
    const char *why=kunlun::flash_attention_reason(a);
    require(!*why,why);
    uint64_t arena=guarded(f.x.size())+guarded(yb);
    if(plan){
        std::cout<<"{\"index\":"<<index<<",\"m\":"<<m<<",\"s\":"<<s<<",\"arena\":"<<arena
          <<",\"active_k\":"<<oracle(kmax)<<",\"active_v\":"<<oracle(vmax)<<",\"y\":"<<yb<<"}\n";
        return 0;
    }
    require(!on("LD_PRELOAD")&&access(argv[5],F_OK)!=0,"isolation");
    for(auto name:{"DENSE54_LIBRARY_REALPATH","DENSE54_XRE_REALPATH","DENSE54_XDNN_REALPATH","DENSE55_K2RT_REALPATH"})
        expect_dso(name);
    const bool use=env57("K2RT_KL1_KV57","1");
    require((use || env57("K2RT_KL1_KV57","0")) && env57("KUNLUN_FLASH_KV_MAX","0") &&
        (m<=128 || (env57("KUNLUN_LARGE_PP","1")&&env57("K2RT_KL1_KV57_WHOLE","1"))),"switch");
    std::lock_guard<std::recursive_mutex> lock(kunlun::runtime_mutex());
    Session ss;
    k2rt_dense_config_v1 cfg{0,K2RT_DENSE_Q4_GUARDS,pci(argv[2]),0,arena,f.x.size(),yb};
    check(ss.api.open(&cfg,&ss.ctx),"open");
    auto c=ss.ctx;
    auto x=static_cast<Byte*>(address(c->x));
    auto y=address(c->y);
    check(guard_write(c,c->x,f.x.size()),"guard input");
    check(guard_write(c,c->y,yb),"guard output");
    check(transfer(c,x,f.x.data(),f.x.size(),kunlun::host_to_device),"x");
    std::vector<float> out(yb/4,std::numeric_limits<float>::quiet_NaN());
    check(transfer(c,y,out.data(),yb,kunlun::host_to_device),"y poison");
    uint32_t reported[2]={};
    uint64_t calls=0;
    {
        kunlun::Kernel fa;
        check(live(c),"live");
        require(kunlun::flash_attention(fa,0,y,yb,x+qo,qb,x+f.ko,s*f.ks,x+f.vo,s*f.vs,x+f.mo,m*f.ms,a),"flash");
        check(kunlun::wait(),"completion");
        const auto peaks=static_cast<const Byte*>(kunlun::flash_inspection(fa).peaks);
        require(peaks,"missing peak");
        calls=kunlun::flash_statistics(fa).calls;
        require(calls==size_t((m+127)/128),"unexpected split");
        for(int j=0;j<2;j++){
            float vals[8];
            check(transfer(c,vals,peaks+j*256,32,kunlun::device_to_host),"peak");
            for(int i=0;i<4;++i)require(std::isfinite(vals[i]) && vals[i]>=0,"invalid lane");
            reported[j]=as_word(*std::max_element(vals,vals+4));
        }
    }
    Bytes back(f.x.size());
    check(transfer(c,out.data(),y,yb,kunlun::device_to_host),"output");
    check(transfer(c,back.data(),x,back.size(),kunlun::device_to_host),"input");
    check(guard_check(c,c->x,f.x.size()),"x guard");
    check(guard_check(c,c->y,yb),"y guard");
    ss.close();
    require(back==f.x,"modified x");
    for(auto v:out)require(std::isfinite(v),"nonfinite y");
    require(reported[0]==oracle(!use&&dirty?0x5000:kmax) &&
            reported[1]==oracle(!use&&dirty?0x5400:vmax),"wrong effective maximum");
    save(argv[5],out);
    std::cout<<"{\"index\":"<<index<<",\"on\":"<<int(use)<<",\"dirty\":"<<int(dirty)
             <<",\"calls\":"<<calls<<",\"k\":"<<reported[0]<<",\"v\":"<<reported[1]<<"}\n";
    return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
