/* SPDX-License-Identifier: Apache-2.0
 * One synchronous request boundary on an already prepared independent graph.
 * Validate every endpoint and terminal fence before the first device operation.
 * The ordinary graph API remains the authority for dispatch and error state.
 */
k2rt_status k2rt_v04_graph_cycle(k2rt_v04_session *s, uint64_t id,
                                  const k2rt_v04_io *io, size_t count,
                                  size_t inputs, size_t *failed_index) {
    if (!failed_index) return K2RT_INVALID;
    *failed_index = SIZE_MAX;
    int rc = check_session(s, true);
    if (rc) return rc;
    if (!io || !inputs || inputs >= count || count > SIZE_MAX / sizeof(*io)) return K2RT_INVALID;
    if (s->report.pending_mask) return K2RT_BUSY;
    replay_graph *g = s->graphs;
    while (g && g->id != id) g = g->next;
    if (!g || g->staging || g->retain_staging) return K2RT_INVALID;
    uint32_t active = 0, used = 0;
    for (size_t i = 0; i < g->count; ++i) {
        const replay_command *cmd = g->commands + i;
        if (cmd->pd >= K2RT_V04_PDS) return K2RT_INVALID;
        const uint32_t bit = 1u << cmd->pd;
        if (cmd->kind == K2RT_V04_GRAPH_LAUNCH || cmd->kind == K2RT_V04_GRAPH_MATRIX ||
            cmd->kind == K2RT_V04_GRAPH_AUX) {
            used |= bit;
            active |= bit;
        } else if (cmd->kind == K2RT_V04_GRAPH_WAIT) {
            active &= ~bit;
        } else return K2RT_UNSUPPORTED;
    }
    if (active || !used) return K2RT_INVALID;
    for (size_t i = 0; i < count; ++i) {
        const k2rt_v04_io *item = io + i;
        rc = check_pd(s, item->pd, true, true);
        if (!rc && (item->reserved || !(used & (1u << item->pd)) ||
                    !item->host || !item->bytes ||
                    !find_buffer(&s->pd[item->pd], item->id, item->offset, item->bytes))) rc = K2RT_INVALID;
        if (rc) return rc;
    }
    for (size_t i = 0; i < inputs; ++i) {
        const k2rt_v04_io *item = io + i;
        rc = k2rt_v04_upload(s, item->pd, item->id, item->offset, item->host, item->bytes);
        if (rc) return rc;
    }
    rc = k2rt_v04_graph_execute(s, id, failed_index);
    if (rc) return rc;
    if (s->report.pending_mask) return K2RT_BUSY;
    for (size_t i = inputs; i < count; ++i) {
        const k2rt_v04_io *item = io + i;
        rc = k2rt_v04_download(s, item->pd, item->id, item->offset, item->host, item->bytes);
        if (rc) return rc;
    }
    return 0;
}
