/* Test-only identity shim. All allocation, numerical and lifecycle controls
 * come from tools/kl1/tests/mock_xre.c. Never link into a release executable. */
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <xpu/runtime.h>

static int selected=-1,reads;
static int fault(const char *kind) {
    const char *s=getenv("K2RT_TEST_FAULT");
    return s && !strcmp(s,kind);
}
int xpu_set_device(int pd) {
    if (pd<0 || pd>1 || (selected!=-1 && selected!=pd)) return 91;
    selected=pd;
    return 0;
}
int xpu_current_device(int *pd) {
    *pd=selected ^ (fault("switch") && ++reads>=2);
    return 0;
}
int xpu_device_get_attr(uint64_t *v,XPUDeviceAttr attr,int pd) {
    if (pd!=selected || (attr!=XPUATTR_PCI_ADDRESS && attr!=XPUATTR_MODEL)) return 92;
    *v=attr==XPUATTR_PCI_ADDRESS ? (fault("pci") ? 257:256) : 0;
    return 0;
}
