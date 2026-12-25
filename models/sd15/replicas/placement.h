#pragma once
#include <unistd.h>

// Owned by this child for its lifetime. The arena adapter obtains the same
// current PD, validates its identity and attaches a private Rust buffer stream.
static int selected_pd() {
    const char *p=std::getenv("K2RT_SD_DOMAIN");
    if (!p || (p[0]!='0' && p[0]!='1') || p[1]) throw std::runtime_error("missing domain");
    return p[0]-'0';
}
static void attest(const char *stage) {
    int pd=-1;
    check(xpu_current_device(&pd),"current device");
    if(pd!=selected_pd()) throw std::runtime_error("domain changed");
    std::printf("replica stage=%s pid=%d pd=%d\n",stage,int(getpid()),pd);
}
static void bind_replica() {
    const int pd=selected_pd();
    int count=0;
    uint64_t pci=0,sku=0;
    check(xpu_device_count(&count),"device count");
    if(count!=2)throw std::runtime_error("K200 topology");
    check(xpu_device_get_attr(&pci,XPUATTR_PCI_ADDRESS,pd),"PCI");
    check(xpu_device_get_attr(&sku,XPUATTR_MODEL,pd),"SKU");
    if(pci!=0x100 || sku!=0)throw std::runtime_error("K200 identity");
    check(xpu_set_device(pd),"select domain");
    attest("enter");
}
