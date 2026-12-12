/* One invocation uses one fresh PD allocation, and accepts no external pointers. */
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#ifdef K2RT_HOST_TEST
#include "mock_endpoint.h"
#else
#include <xpu/runtime.h>
#endif

static int failed(const char *op,int rc) {
    fprintf(stderr,"endpoint failure op=%s rc=%d\n",op,rc);
    return 2;
}
int main(int argc,char **argv) {
    if (argc!=2 || (strcmp(argv[1],"0") && strcmp(argv[1],"1"))) return 1;
    const int pd=argv[1][0]-'0';
    _Alignas(64) unsigned char data[64],back[64];
    if (fread(data,1,sizeof(data),stdin)!=sizeof(data) || fgetc(stdin)!=EOF || ferror(stdin)) return 1;
    for (size_t j=0;j<64;j++) back[j]=(unsigned char)~data[j];
    int active=-1;
    uint64_t pci=0,model=0;
    int rc=xpu_set_device(pd);
    if (!rc) rc=xpu_current_device(&active);
    if (!rc) rc=xpu_device_get_attr(&pci,XPUATTR_PCI_ADDRESS,pd);
    if (!rc) rc=xpu_device_get_attr(&model,XPUATTR_MODEL,pd);
    if (rc || pd!=active || pci!=0x100 || model) return failed("identity",rc);
    void *mem=NULL;
    rc=xpu_malloc(&mem,64,XPU_MEM_MAIN);
    if (rc || !mem) return failed("allocate",rc);
    uintptr_t addr=(uintptr_t)mem;
    if (addr%64) return failed("alignment",xpu_free(mem));
    /* Copy or wait failure leaves completion unknown. Never race a second API call
       against such a request. The outer operator checks the device and quarantines. */
    rc=xpu_memcpy(mem,data,64,XPU_HOST_TO_DEVICE);
    if (rc) return failed("upload",rc);
    rc=xpu_wait(NULL);
    if (rc) return failed("upload_wait",rc);
    rc=xpu_memcpy(back,mem,64,XPU_DEVICE_TO_HOST);
    if (rc) return failed("download",rc);
    rc=xpu_free(mem);
    if (rc || memcmp(data,back,64)) return failed("release_or_readback",rc);
    fprintf(stderr,"owned pd=%d pci=0x100 model=0 pid=%ld addr=0x%" PRIxPTR
                   " alloc=64 H2D=64 upload_wait=1 D2H=64 release=1 equal=1\n",pd,(long)getpid(),addr);
    return fwrite(back,1,64,stdout)==64 && !fflush(stdout) ? 0 : 3;
}
