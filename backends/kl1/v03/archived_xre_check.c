#include "archived_xre.h"

#define REQUIRE_MATCH(field,fn) \
    _Static_assert(_Generic(&(fn),__typeof__(((k2rt_v03_xre*)0)->field):1,default:0), \
                   "XRE declaration differs from " #field)
REQUIRE_MATCH(create_cl_func,xpu_create_cl_func);
REQUIRE_MATCH(launch_config,xpu_launch_config);
REQUIRE_MATCH(launch_argument_set,xpu_launch_argument_set);
REQUIRE_MATCH(launch_async,xpu_launch_async);
REQUIRE_MATCH(wait,xpu_wait);
#undef REQUIRE_MATCH

_Static_assert(sizeof(XPUStream)==8 && sizeof(XPUFunc)==8,"64-bit XRE handle ABI");
_Static_assert(sizeof(uint32_t)==4 && sizeof(size_t)==8,"XRE scalar/host ABI");
_Static_assert(_Generic(&xpu_set_device,int (*)(int):1,default:0),"PD selector");
_Static_assert(_Generic(&xpu_current_device,int (*)(int*):1,default:0),"PD identity");
_Static_assert(_Generic(&xpu_stream_create,int (*)(XPUStream*):1,default:0),"stream creation");
_Static_assert(_Generic(&xpu_stream_destroy,int (*)(XPUStream):1,default:0),"stream lifetime");
_Static_assert(_Generic(&xpu_malloc,int (*)(void**,uint64_t,XPUMemoryKind):1,default:0),"buffer ABI");
_Static_assert(_Generic(&xpu_free,int (*)(void*):1,default:0),"buffer retirement");
_Static_assert(_Generic(&xpu_memcpy,int (*)(void*,const void*,uint64_t,XPUMemcpyKind):1,default:0),"copy ABI");

k2rt_v03_xre k2rt_v03_archived_xre_compile_probe(void) {
    return k2rt_v03_archived_xre_calls();
}
