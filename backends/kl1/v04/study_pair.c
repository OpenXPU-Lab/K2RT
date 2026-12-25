/* SPDX-License-Identifier: Apache-2.0
 * Explicit opt-in measurement build. The production provider never uses
 * a second stream for a dependency edge or exports this experiment.
 */
#include "provider.c"

/* Modes 0 / 1 isolate a lane. 2 interleaves the two launches on a single
 * stream and 3 uses separate streams on one PD. The outer controller admits
 * the exact image, geometry and extent of each invocation independently. */
int k2rt_study_pair(k2rt_v04_session *s, uint32_t pd, uint32_t mode, uint32_t repeats,
                    uint64_t a, const k2rt_v04_arg *x, uint64_t b, const k2rt_v04_arg *y,
                    uint64_t *timing) {
    int rc = check_pd(s, pd, true, true);
    if (rc) return rc;
    if (!s->mixed || !timing || !x || !y || mode > 3 || !repeats || repeats > 128)
        return K2RT_INVALID;
    const kernel *kernels[2];
    uint64_t args[2][K2RT_V04_ARGS];
    rc = prepare_launch(s, pd, a, x, 9, &kernels[0], args[0]);
    if (!rc) rc = prepare_launch(s, pd, b, y, 9, &kernels[1], args[1]);
    if (rc) return rc;
    /* Require separate allocations, including for every immutable tensor. */
    const k2rt_v04_arg *ptrs[9] = {x,x+1,x+2,x+3,y,y+1,y+2,y+3,y+4};
    for (unsigned i = 0; i < 9; ++i) {
        if (ptrs[i]->kind != K2RT_V04_PTR) return K2RT_INVALID;
        for (unsigned j = 0; j < i; ++j)
            if (ptrs[i]->value == ptrs[j]->value) return K2RT_INVALID;
    }
    for (unsigned i = 0; i < 9; ++i)
        if ((i >= 4 && x[i].kind != K2RT_V04_U32) || (i >= 5 && y[i].kind != K2RT_V04_U32))
            return K2RT_INVALID;
    if ((rc = select_owner(s, pd))) return rc;
    domain *d = &s->pd[pd];
    XPUStream primary = d->stream, aux = NULL;
    if (mode == 3) {
        int sdk = xpu_stream_create(&aux);
        if (sdk || !aux || aux == primary) {
            d->uncertain = true;
            return fault(s, pd, K2RT_V04_STREAM, K2RT_BACKEND, sdk);
        }
    }
    uint64_t start = now_ns();
    for (unsigned i = 0; i < repeats && !rc; ++i) {
        if (mode != 1) rc = launch_prepared(s, pd, kernels[0], args[0]);
        if (!rc && mode != 0) {
            rc = launch_on_stream(s, pd, aux ? aux : primary, kernels[1], args[1]);
        }
    }
    uint64_t submitted = now_ns();
    if (aux) {
        const int sdk = xpu_wait(aux);
        if (sdk) {
            d->uncertain = true;
            return fault(s, pd, K2RT_V04_WAIT, K2RT_BACKEND, sdk);
        }
        s->report.waits++;
    }
    const int drain = k2rt_v04_wait(s, pd);
    uint64_t done = now_ns();
    if (aux) {
        const int sdk = xpu_stream_destroy(aux);
        if (sdk) {
            d->uncertain = true;
            return fault(s, pd, K2RT_V04_RELEASE, K2RT_BACKEND, sdk);
        }
    }
    if (rc || drain) return rc ? rc : drain;
    if (!start || submitted < start || done < submitted) return K2RT_FAILED;
    timing[0] = submitted - start;
    timing[1] = done - submitted;
    return 0;
}
