/* Linux linker wrappers for the four XRE entry points used by Queue.submit.
 * Capture one graph only. Calls outside its dynamic scope pass through. */
#include "internal.h"
#include "probe.h"
#include <stdbool.h>
#include <stddef.h>
#include <xpu/runtime.h>

_Thread_local submit_row *capture;
extern int __real_xpu_current_device(int *);
extern int __real_xpu_launch_config(int, int, XPUStream);
extern int __real_xpu_launch_argument_set(const void *, size_t, size_t);
extern int __real_xpu_launch_async(XPUFunc);

#define SCOPE(tag, call) do {                                             \
    submit_row *r=capture;                                                \
    if (!r) return (call);                                                \
    if (r->count>=12 || (tag)!=1+r->count%6) return K2RT_INVALID;         \
    sdk_span *s=&r->sdk[r->count++];                                      \
    s->kind=(tag);                                                        \
    s->begin=kl1_now();                                                   \
    int rc=(call);                                                        \
    s->end=kl1_now();                                                     \
    return rc;                                                            \
} while (0)

int __wrap_xpu_current_device(int *pd) {
    SCOPE(1u, __real_xpu_current_device(pd));
}
int __wrap_xpu_launch_config(int clusters, int cores, XPUStream stream) {
    SCOPE(2u, __real_xpu_launch_config(clusters,cores,stream));
}
int __wrap_xpu_launch_argument_set(const void *arg, size_t n, size_t offset) {
    if (capture && (n!=8 || offset%8 || offset>16)) return K2RT_INVALID;
    SCOPE(3u+offset/8, __real_xpu_launch_argument_set(arg,n,offset));
}
int __wrap_xpu_launch_async(XPUFunc func) {
    SCOPE(6u, __real_xpu_launch_async(func));
}
