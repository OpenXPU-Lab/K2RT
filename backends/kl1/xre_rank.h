/* SPDX-License-Identifier: Apache-2.0 */
#pragma once
#include <stdint.h>
#include <xpu/runtime.h>

typedef struct {
    int slot;
    int sdk;
    const char *step;
} k2rt_xre_rank;

static inline k2rt_xre_rank k2rt_xre_rank_result(int slot,int sdk,const char *step) {
    k2rt_xre_rank result={slot,sdk,step};
    return result;
}

static inline k2rt_xre_rank k2rt_xre_find_rank_slot(uint32_t pd) {
    enum { MAX_VISIBLE = 64 };
    int count=-1, ids[MAX_VISIBLE];
    int rc=xpu_device_count(&count);
    if (rc || count<1 || count>MAX_VISIBLE)
        return k2rt_xre_rank_result(-1,rc,"device_count");
    for (int i=0;i<count;i++) ids[i]=-1;
    rc=xpu_device_list(ids);
    if (rc) return k2rt_xre_rank_result(-1,rc,"device_list");
    int slot=-1;
    for (int i=0;i<count;i++) {
        if (ids[i]<0) return k2rt_xre_rank_result(-1,0,"device_list");
        for (int j=0;j<i;j++)
            if (ids[j]==ids[i]) return k2rt_xre_rank_result(-1,0,"device_list");
        if (ids[i]==(int)pd) slot=i;
    }
    return k2rt_xre_rank_result(slot,0,"device_list");
}

static inline k2rt_xre_rank k2rt_xre_check_rank_slot(uint32_t pd,int slot) {
    int current=-1;
    int rc=xpu_current_device(&current);
    if (rc || current!=slot) return k2rt_xre_rank_result(-1,rc,"current_device");
    uint64_t pci=0,model=0,devid=0,onboard=0;
    rc=xpu_device_get_attr(&pci,XPUATTR_PCI_ADDRESS,slot);
    if (rc) return k2rt_xre_rank_result(-1,rc,"pci_address");
    rc=xpu_device_get_attr(&model,XPUATTR_MODEL,slot);
    if (rc || pci!=0x100 || model!=0)
        return k2rt_xre_rank_result(-1,rc,"model");
    rc=xpu_device_get_attr(&devid,XPUATTR_DEVID,slot);
    if (rc) return k2rt_xre_rank_result(-1,rc,"devid");
    rc=xpu_device_get_attr(&onboard,XPUATTR_ONBOARDID,slot);
    if (rc || devid!=pd || onboard!=pd)
        return k2rt_xre_rank_result(-1,rc,"onboardid");
    return k2rt_xre_rank_result(slot,0,"");
}

static inline k2rt_xre_rank k2rt_xre_select_rank(uint32_t pd) {
    k2rt_xre_rank rank=k2rt_xre_find_rank_slot(pd);
    if (rank.slot<0) return rank;
    int rc=xpu_set_device(rank.slot);
    if (rc) return k2rt_xre_rank_result(-1,rc,"set_device");
    return k2rt_xre_check_rank_slot(pd,rank.slot);
}
