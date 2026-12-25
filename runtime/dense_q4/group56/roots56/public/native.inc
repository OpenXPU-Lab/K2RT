// SPDX-License-Identifier: Apache-2.0
// Called inside controlled() after live(ctx) and interval(). A token guards
// against reusing a retired address. The traditional run() cannot use arenas.
static bool group_view56(k2rt_dense_q4 *ctx,const k2rt_dense_root_v1 &token,
                         const k2rt_dense_span_v1 &span,const DeviceInterval &v) {
    if (token.owner || token.id) {
        if (!token.owner || !token.id) return false;
        auto it=find_root(ctx,token);
        return it!=ctx->roots.end() && span.base==it->range.address+guard_bytes &&
               span.bytes==it->logical && root_contains_or_disjoint(*it,span,v);
    }
    // Never accept a live root as an external borrow, even via a subspan.
    for (const auto &r:ctx->roots)
        if (overlaps({span.base,span.base+span.bytes},{r.range.address,r.range.address+r.range.bytes}))
            return false;
    return true;
}
static bool group_scales56(const k2rt_dense_q4 *ctx,uintptr_t ptr,size_t bytes) {
    if (!ptr || bytes>UINTPTR_MAX-ptr) return false;
    for (const auto &r:ctx->roots)
        if (overlaps({ptr,ptr+bytes},{r.range.address,r.range.address+r.range.bytes})) return false;
    return true;
}
