#pragma once
// Offline injection variant only. Reuse the same copy/stream simulator,
// failing one PD only when the actual arithmetic submission is reached.
#include <algorithm>
#include <cmath>
#include <vector>
#include <xpu/runtime.h>
#define add simulated_add
#include "../../../../resident/mock/xpu/xdnn.h"
#undef add
namespace baidu::xpu::api {
inline int add(Context *c,const float *x,const float *w,float *y,int64_t n) {
    int rc=simulated_add(c,x,w,y,n);
    if(!rc && fault("add")) return 93;
    if(!rc && fault("add_wait")) assert(!setenv("K2RT_MOCK_FAIL","wait",1));
    return rc;
}
}
