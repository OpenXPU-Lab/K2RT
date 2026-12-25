/* Shared rank and pool XRE enumeration double. Include after current and fault(). */
#pragma once

static int visible_pd(void) {
    const char *value=getenv("K2RT_TEST_VISIBLE_PD");
    if (!value) return -1;
    assert((value[0]=='0' || value[0]=='1') && value[1]=='\0');
    return value[0]-'0';
}
static int physical_pd(int slot) {
    int visible=visible_pd();
    assert(slot>=0 && slot<(visible<0?2:1));
    return visible<0 ? slot : visible;
}
int xpu_device_count(int *count) {
    *count=visible_pd()<0 ? 2 : 1;
    return 0;
}
int xpu_device_list(int *ids) {
    int count;
    xpu_device_count(&count);
    for (int slot=0;slot<count;++slot) ids[slot]=physical_pd(slot);
    if (count==2 && fault("ids-duplicate")) ids[0]=ids[1];
    return 0;
}
int xpu_set_device(int slot) {
    (void)physical_pd(slot);
    current=slot;
    return 0;
}
int xpu_device_get_attr(uint64_t *v,XPUDeviceAttr attr,int slot) {
    assert(slot==current);
    int physical=physical_pd(slot);
    switch (attr) {
    case XPUATTR_PCI_ADDRESS: *v=fault("pci") ? 0x200 : 0x100; break;
    case XPUATTR_MODEL:
    case XPUATTR_BOARDID: *v=0; break;
    case XPUATTR_DEVID:
    case XPUATTR_ONBOARDID: *v=(uint64_t)physical; break;
    default: assert(!"unexpected device attribute");
    }
    return 0;
}
