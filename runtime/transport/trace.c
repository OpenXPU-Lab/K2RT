/* Transport adds physical/slot identity to the existing rank SDK trace. */
#include "../rank/trace.c"

REAL(device_count); REAL(device_list); REAL(device_get_attr);
static int visible_count;

int __wrap_xpu_device_count(int *count) {
    int rc=__real_xpu_device_count(count);
    visible_count=rc ? 0 : *count;
    return log_event("count",rc,rc ? 0 : (uint64_t)visible_count,0,0);
}

int __wrap_xpu_device_list(int *ids) {
    int rc=__real_xpu_device_list(ids);
    log_event("list",rc,0,0,0);
    if (!rc && visible_count>0 && visible_count<=64)
        for (int slot=0;slot<visible_count;slot++)
            log_event("ordinal",0,slot,(uint64_t)ids[slot],0);
    return rc;
}

int __wrap_xpu_device_get_attr(uint64_t *value,XPUDeviceAttr attr,int slot) {
    int rc=__real_xpu_device_get_attr(value,attr,slot);
    return log_event("attr",rc,slot,attr,rc ? 0 : *value);
}
