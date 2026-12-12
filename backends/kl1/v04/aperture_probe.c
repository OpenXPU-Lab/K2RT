/* Isolated placement probe with access to the unchanged provider's owned allocations. */
#include "provider.c"

k2rt_status k2rt_v04_probe_aperture(k2rt_v04_session *s, uint32_t pd, uint64_t id,
                                   uint64_t bytes, uint64_t *base) {
    int rc = check_pd(s, pd, true, true);
    if (rc) return rc;
    if (!base || *base || !bytes) return K2RT_INVALID;
    domain *owner = &s->pd[pd];
    const buffer *allocation = find_buffer(owner, id, 0, bytes);
    if (!allocation || allocation->bytes != bytes) return K2RT_INVALID;
    rc = select_owner(s, pd);
    if (rc) return rc;
    uint64_t current = 0;
    rc = s->buffers.view(owner->owner, id, 0, bytes, &current);
    if (rc) return rc;
    if (current != allocation->base || current % 64) return K2RT_OWNER;
    if (!aperture(current, bytes)) return K2RT_UNSUPPORTED;
    *base = current;
    return K2RT_OK;
}
