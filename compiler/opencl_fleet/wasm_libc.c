/* Test-only scratch for the four bounded WASM controls. */
#include <stddef.h>
#include <stdint.h>
static uint64_t scratch[4096];
static size_t used;
void *malloc(size_t n) {
    if (n>sizeof scratch-used) return NULL;
    void *p=(uint8_t *)scratch+used;
    used=(used+n+7)&~(size_t)7;
    return p;
}
void free(void *ptr) { (void)ptr; }
void *memcpy(void *dst,const void *src,size_t n) {
    for (size_t i=0;i<n;i++) ((uint8_t*)dst)[i]=((const uint8_t*)src)[i];
    return dst;
}
void *memset(void *dst,int v,size_t n) {
    for (size_t i=0;i<n;i++) ((uint8_t*)dst)[i]=(uint8_t)v;
    return dst;
}
