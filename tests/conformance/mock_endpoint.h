/* Unit tests only. No vendor headers, no hardware. */
#include <stdlib.h>
enum {XPUATTR_PCI_ADDRESS=1,XPUATTR_MODEL,XPU_MEM_MAIN,XPU_HOST_TO_DEVICE,XPU_DEVICE_TO_HOST};
static int owner=-1,phase=0;
static _Alignas(64) unsigned char block[64];
static int fault(const char *op) {const char *v=getenv("K2RT_TEST");return v&&!strcmp(v,op);}
static int xpu_set_device(int p){owner=p;return p!=0 && p!=1;}
static int xpu_current_device(int *p){*p=fault("owner")?1-owner:owner;return 0;}
static int xpu_device_get_attr(uint64_t *v,int a,int p){*v=a==XPUATTR_PCI_ADDRESS?256:0;return p!=owner||fault("pci");}
static int xpu_malloc(void **p,size_t n,int k){*p=block;return n!=64||k!=XPU_MEM_MAIN||fault("alloc");}
static int xpu_memcpy(void *dst,const void *src,size_t n,int k){
    if(n!=64)return 1;
    if(k==XPU_HOST_TO_DEVICE && dst==block && phase==0 && !fault("copy"))phase=1;
    else if(k==XPU_DEVICE_TO_HOST && src==block && phase==2 && !fault("read"))phase=3;
    else return 2;
    memcpy(dst,src,n);
    if(k==XPU_DEVICE_TO_HOST && fault("mismatch"))((unsigned char *)dst)[2]^=1;
    return 0;
}
static int xpu_wait(void *stream){return stream||phase++!=1||fault("wait");}
static int xpu_free(void *p){return p!=block||phase++!=3||fault("free");}
