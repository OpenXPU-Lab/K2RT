#include "abi.h"
#include <assert.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
int main(void){
    unsigned char bytes[sizeof(k2rt_api_v1)+16];
    const unsigned base=offsetof(k2rt_api_v1,ticket_query),full=sizeof(k2rt_api_v1);
    const struct {uint32_t major,lo,hi,cap; int ok; uint32_t minor,written;} cases[]={
        {1,0,0,base,1,0,base},{1,0,1,base,1,0,base},{1,0,1,full,1,1,full},
        {1,0,99,full+16,1,1,full},{1,1,1,base,0,0,0},{2,0,1,full,0,0,0},
        {1,0,1,base-1,0,0,0},{1,2,1,full,0,0,0}};
    for(unsigned i=0;i<sizeof(cases)/sizeof(*cases);i++){
        k2rt_request r={cases[i].major,cases[i].lo,cases[i].hi,0,cases[i].cap};
        memset(bytes,0xa5,sizeof(bytes)); uint32_t n=~0u;
        int rc=k2rt_get_api(&r,bytes,&n); assert((!rc)==cases[i].ok && n==cases[i].written);
        for(size_t j=n;j<sizeof(bytes);j++)assert(bytes[j]==0xa5);
        if(!rc){
            k2rt_api_v1 accepted={0};memcpy(&accepted,bytes,n);
            assert(accepted.major==1 && accepted.minor==cases[i].minor && accepted.bytes==n);
            assert(accepted.wait(NULL,0)==3);
        }
    }
    printf("PASS 8 ABI prefix cases; minor0=%u minor1=%u; caller tail unchanged\n",base,full);
}

