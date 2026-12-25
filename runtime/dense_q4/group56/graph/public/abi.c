// SPDX-License-Identifier: Apache-2.0
#include "k2rt_dense_group56.h"
#include <stdio.h>
#include <assert.h>
int main(void){
    k2rt_dense_group56_api a={0};uint32_t w=42;
    k2rt_request r={1,0,0,0,sizeof a};
    assert(k2rt_dense_group56_get_api(&r,&a,&w)==0 && w==sizeof a && a.major==1 && a.run);
    assert(a.run(NULL,NULL)==K2RT_OWNER);
    r.major=2;assert(k2rt_dense_group56_get_api(&r,&a,&w)==K2RT_VERSION && !w);
    r.major=1;r.table_capacity--;assert(k2rt_dense_group56_get_api(&r,&a,&w)==K2RT_VERSION && !w);
    r.reserved=1;assert(k2rt_dense_group56_get_api(&r,&a,&w)==K2RT_INVALID && !w);
    k2rt_dense_q4_api_v11 o={0};k2rt_request s={1,1,1,0,sizeof o};
    assert(!k2rt_dense_q4_get_api(&s,&o,&w) && w==sizeof o && o.borrow_workspace);
    printf("group56 C11 table=%zu view=%zu dense=%u device_open=0\n",sizeof a,sizeof(k2rt_dense_group56),w);
}
