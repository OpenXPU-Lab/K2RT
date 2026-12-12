// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "w53_images.h"
#include "sd14_policy.h"

namespace sd14 {
using w53::Image;
inline unsigned pci=0;
inline unsigned counts[5]{};
inline const float *exp_table=nullptr;
inline constexpr unsigned limit[5]={0,0,1440,640,320};

inline unsigned index(Image role) {return static_cast<unsigned>(role);}

inline void device(const char *phase) {
    check_locks();
    armed=true;
    check(xpu_set_device(0),"W53 select PD0");
    int pd=-1;
    uint64_t locus=0,model=UINT64_MAX;
    check(xpu_current_device(&pd),"W53 device identity");
    require(pd==0,"W53 physical PD0 required");
    check(xpu_device_get_attr(&locus,XPUATTR_PCI_ADDRESS,pd),"W53 PCI attribute");
    check(xpu_device_get_attr(&model,XPUATTR_MODEL,pd),"W53 model attribute");
    require(locus==0x100 && model==0,"W53 card identity");
    pci=static_cast<unsigned>(locus);
    std::printf("SD14_OWNER_ENTER %s pd=%d pci=%u\n",phase,pd,pci);
}

inline image_route route(Image role,const char *entry,unsigned rows,unsigned keys,unsigned width,unsigned mode,unsigned words,unsigned use_pci) {
    const unsigned i=index(role);
    return {IMAGE_EXTERNAL,entry,metadata[i].phase,2,0,use_pci,rows,keys,width,mode,4,8,words,metadata[i].pc};
}

inline bool dimensions(Image role,unsigned rows,unsigned keys,unsigned width,unsigned mode,unsigned words) {
    switch(role) {
    case Image::full:
        return rows==4096 && keys==4096 && width==40 && mode==2 && words==15;
    case Image::cross:
        return keys==77 && mode==3 && words==16 &&
            ((rows==4096 && width==40) || (rows==1024 && width==80) ||
             (rows==256 && width==160) || (rows==64 && width==160));
    case Image::geglu:
        return keys==0 && mode==2 && words==10 &&
            ((rows==8192 && width==1280) || (rows==2048 && width==2560) ||
             ((rows==512 || rows==128) && width==5120));
    default:
        return false;
    }
}

inline w53::RequestImages bind(image_sha256_fn hash) {
    w53::RequestImages out;
    for(unsigned i=0;i<out.size();++i) {
        const auto role=static_cast<Image>(i);
        const auto &known=metadata[i];
        const auto binding=route(role,known.entry,0,0,0,0,0,0x100);
        const image_policy policy{binding,IMAGE_BIND_ONLY,w53::assets[i].bytes,known.extent,w53::assets[i].sha,known.extent_sha};
        out[i]=w53::checked_payload(w53::assets[i],std::getenv(w53::assets[i].option),hash,&policy,&binding,IMAGE_BIND_ONLY);
        if(out[i].entry!=known.entry)throw std::runtime_error("W53 entry differs from linked ELF");
        std::printf("SD14_IMAGE_BOUND %s\n",known.phase);
    }
    return out;
}

inline void span(const void *pointer,size_t elements) {
    const uintptr_t addr=reinterpret_cast<uintptr_t>(pointer);
    require(addr && elements && elements<=SIZE_MAX/sizeof(float),"W53 scratch span size");
    auto it=scratch.live.upper_bound(const_cast<void*>(pointer));
    require(it!=scratch.live.begin(),"W53 scratch span lacks a live owner");
    --it;
    const uintptr_t start=it->second.address;
    const auto bytes=elements*sizeof(float);
    require(addr>=start && addr-start<=it->second.bytes && bytes<=it->second.bytes-(addr-start),
            "W53 scratch span exceeds its live lease");
}

inline void attest_exp(const float *table) {
    require(table && !exp_table,"W53 EXP table provenance");
    exp_table=table;
}

inline void dispatch(Image role,const std::string &symbol,XPUFunc fn,unsigned rows,unsigned keys,unsigned width,unsigned mode,unsigned words) {
    const unsigned i=index(role);
    const auto &known=metadata[i];
    int pd=-1;
    check(xpu_current_device(&pd),"W53 dispatch current device");
    require(armed && pd==0 && pci==0x100 && fn && counts[i]<limit[i] && dimensions(role,rows,keys,width,mode,words),
            "W53 route or dispatch limit");
    const auto reviewed=route(role,known.entry,rows,keys,width,mode,words,0x100);
    const auto actual=route(role,symbol.c_str(),rows,keys,width,mode,words,pci);
    const image_policy policy{reviewed,IMAGE_DISPATCH,w53::assets[i].bytes,known.extent,w53::assets[i].sha,known.extent_sha};
    require(image_route_matches(&policy,&actual,IMAGE_DISPATCH),"W53 dispatch binding");
    ++counts[i];
}

inline void plans_complete() {
    for(unsigned i=0;i<5;++i)require(counts[i]==limit[i],"W53 dispatch inventory");
    std::printf("SD14_DISPATCH_COMPLETE resident=0 reverse=0 full=1440 cross=640 geglu=320\n");
}
}
