#ifndef K2RT_KL1_V03_ARCHIVED_XRE_H
#define K2RT_KL1_V03_ARCHIVED_XRE_H

#include "v03.h"
#include <xpu/runtime.h>

/* Opt-in, link-time SDK adapter for a separately admitted provider.
 * Constructing the table takes function addresses without calling the SDK.
 * The base SDK exports no documented kernel-function retirement function. */
static inline k2rt_v03_xre k2rt_v03_archived_xre_calls(void) {
    k2rt_v03_xre result={
        K2RT_V03_MAJOR,sizeof(result),xpu_create_cl_func,xpu_launch_config,
        xpu_launch_argument_set,xpu_launch_async,xpu_wait,NULL
    };
    return result;
}

#endif
