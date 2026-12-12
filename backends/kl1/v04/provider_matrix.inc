#include "../../../tensor/kl1_matrix/triple_c.h"
/* Optional XDNN command on the same owner, stream and allocation registry.
 * Layouts are ABI-specific. No SDK device address crosses the provider ABI. */
typedef struct {
    uint64_t f, m, n, k;
    unsigned terms, planes;
    bool stacked, wide;
    unsigned char *views[4];
} matrix_command;

static int prepare_matrix(k2rt_v04_session *s, uint32_t pd,
                          const k2rt_v04_arg *args, size_t count, matrix_command *out) {
    if (!args || (count != 8 && count != 9 && count != 10)) return K2RT_INVALID;
    domain *d = &s->pd[pd];
    for (unsigned i = 4; i < count; ++i)
        if (args[i].kind != K2RT_V04_U32 || args[i].value > UINT32_MAX ||
            args[i].offset || args[i].bytes || args[i].reserved) return K2RT_INVALID;
    const uint64_t f = count == 9 ? args[4].value : 1;
    const uint64_t m = args[count-4].value, n = args[count-3].value, k = args[count-2].value, terms = args[count-1].value;
    if (!f || f>8 || n*f>131072 || k%(64*f) || (count==9 && (f<2 || terms!=6))) return K2RT_INVALID;
    const bool joined = count == 10 && m == 96 && terms == 1 && args[5].value == 1;
    if ((!joined && m != 32) || !n || n > 131072 || n % 32 || !k || k > 16384 || k % 64 ||
        (terms != 1 && terms != 3 && terms != 4 && terms != 6) || n*k>INT32_MAX) return K2RT_INVALID;
    const int stacked = count == 10;
    const int wide = stacked && terms==3 && args[5].value==1;
    if (stacked && ((!wide && terms != 1) || (args[4].value != 3 && args[4].value != 2) ||
                    (args[5].value != 1 && args[5].value != 3) ||
                    n%(32*args[4].value*args[5].value) || k*args[5].value > 16384)) return K2RT_INVALID;
    const uint64_t planes = terms == 6 ? 3 : (terms > 1 ? 2 : 1);
    const uint64_t sizes[] = {m*k*(wide ? 3 : planes), stacked ? 128 : planes*64, stacked ? n*k : (n*k+64)*planes, (m*n*f*4+64)*terms};
    unsigned char **v = out->views;
    for (unsigned i=0; i<4; ++i) {
        const k2rt_v04_arg *a = args+i;
        if (a->kind != K2RT_V04_PTR || a->reserved || a->bytes != sizes[i]) return K2RT_INVALID;
        const buffer *b = find_buffer(d, a->value, a->offset, a->bytes);
        if (!b) return K2RT_INVALID;
        uint64_t p=b->base+a->offset;
        if (p % 64 || !aperture(p,a->bytes)) return K2RT_UNSUPPORTED;
        for (unsigned j=0;j<i;++j)
            if ((uintptr_t)v[j]<p+a->bytes && p<(uintptr_t)v[j]+sizes[j]) return K2RT_INVALID;
        v[i]=(unsigned char *)(uintptr_t)p;
    }
    out->f = f;
    out->m = m;
    out->n = n;
    out->k = k;
    out->terms = terms;
    out->planes = planes;
    out->stacked = stacked;
    out->wide = wide;
    return 0;
}

static int validate_matrix_owner(k2rt_v04_session *s, uint32_t pd) {
    domain *d = &s->pd[pd];
    const int rc = select_owner(s, pd);
    if (rc || d->matrix) return rc;
    const int sdk = kl1m_open(d->stream, &d->matrix);
    if (sdk == K2RT_RELEASE) return release_fault(s, pd, K2RT_RELEASE, sdk);
    return (sdk || !d->matrix) ? fault(s, pd, K2RT_V04_CONFIG, K2RT_BACKEND, sdk) : 0;
}

static int matrix_prepared(k2rt_v04_session *s, uint32_t pd, const matrix_command *cmd) {
    domain *d = &s->pd[pd];
    const int rc = select_owner(s, pd);
    if (rc) return rc;
    if (!d->matrix) return K2RT_INVALID;
    const uint64_t f = cmd->f, m = cmd->m, n = cmd->n, k = cmd->k;
    const unsigned terms = cmd->terms, planes = cmd->planes;
    const bool stacked = cmd->stacked, wide = cmd->wide;
    unsigned char *const *v = cmd->views;
    const unsigned stride=terms==6 ? 3 : 2;
    void *ptrs[24] = {0};
    for (unsigned i=0;i<(wide ? 1 : planes);++i) {
        ptrs[i]=v[0]+m*k*i;
        ptrs[stride+i]=v[1]+64*i;
        ptrs[2*stride+i]=v[2]+n*k*i;
        ptrs[3*stride+i]=stacked ? v[1]+64 : v[2]+n*k*planes+64*i;
    }
    for (unsigned i=0;i<terms;++i) {
        ptrs[4*stride+i]=v[3]+64*terms+4*m*n*f*i;
        ptrs[6*stride+i]=v[3]+64*i;
    }
    const uint64_t start=now_ns();
    d->pending=true;
    s->report.pending_mask |= 1u<<pd;
    s->report.launch_attempts+=terms;
    int sdk=0;
    if (wide) {
        /* P[plane,32,weight_planes*N], scales occupy the first three cache lines.
         * kl1m_run(...,1) requires all unused slots null. */
        for (unsigned i=0;!sdk && i<3;++i) {
            void *one[16]={0};
            one[0]=v[0]+m*k*i;
            one[2]=v[1];
            one[4]=v[2];
            one[6]=v[1]+64;
            one[8]=v[3]+192+4*m*n*i;
            one[12]=v[3]+64*i;
            sdk=kl1m_run(d->matrix,d->stream,m,n,k,1,one);
        }
    } else {
        sdk=terms==6 ? kl1m_run6(d->matrix,d->stream,m,n*f,k/f,ptrs) : kl1m_run(d->matrix,d->stream,m,n,k,terms,ptrs);
    }
    record_time(&s->report.launch_ns,start);
    if (sdk) {
        d->ambiguous=true;
        s->report.ambiguous_mask |= 1u<<pd;
        return fault(s,pd,K2RT_V04_LAUNCH,K2RT_BACKEND,sdk);
    }
    s->report.launches+=terms;
    return 0;
}

k2rt_status k2rt_v04_matrix(k2rt_v04_session *s, uint32_t pd,
                            const k2rt_v04_arg *args, size_t count, uint32_t validate) {
    int rc = check_pd(s, pd, true, validate != 0);
    if (rc) return rc;
    if (validate > 1) return K2RT_INVALID;
    matrix_command command;
    rc = prepare_matrix(s, pd, args, count, &command);
    if (rc) return rc;
    return validate ? validate_matrix_owner(s, pd) : matrix_prepared(s, pd, &command);
}
