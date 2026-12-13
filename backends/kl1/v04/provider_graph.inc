/* Graph-only stages of one host-staged bridge of at most COPY_CHUNK bytes.
 * These use the same public descriptor fields as K2RT_V04_GRAPH_COPY. */
enum { GRAPH_COPY_READ = 5, GRAPH_COPY_WRITE = 6 };

typedef struct {
    uint32_t dst_pd;
    uint64_t id, offset, dst_id, dst_offset, bytes;
} graph_copy;

typedef struct {
    uint32_t kind, pd;
    union {
        struct {
            const kernel *program;
            uint64_t packed[K2RT_V04_ARGS];
        } launch;
#ifdef K2RT_ENABLE_XDNN_MATRIX
        matrix_command matrix;
#endif
        graph_copy copy;
    } operation;
} replay_command;

typedef struct replay_graph {
    struct replay_graph *next;
    uint64_t id;
    size_t count;
    uint32_t parallel_domains;
    void *staging;
    bool retain_staging;
    replay_command commands[];
} replay_graph;

static void free_graph(replay_graph *graph) {
    /* A failed SDK transfer can leave the host buffer in use. The
     * process owns that staging memory until process exit. */
    if (!graph->retain_staging) free(graph->staging);
    free(graph);
}

static void clear_graphs(k2rt_v04_session *s) {
    while (s->graphs) {
        replay_graph *graph = s->graphs;
        s->graphs = graph->next;
        free_graph(graph);
    }
}

static uint64_t next_graph_id(void) {
    static atomic_uint_fast64_t sequence;
    uint_fast64_t id = atomic_load_explicit(&sequence, memory_order_relaxed);
    do {
        if (id == UINT64_MAX) return 0;
    } while (!atomic_compare_exchange_weak_explicit(&sequence, &id, id + 1,
                                                     memory_order_relaxed, memory_order_relaxed));
    return id + 1;
}

static int prepare_command(k2rt_v04_session *s, const k2rt_v04_graph_command *in,
                           replay_command *out) {
    const uint32_t pd = in->pd;
    out->kind = in->kind;
    out->pd = pd;
    int rc;
    switch (in->kind) {
    case K2RT_V04_GRAPH_LAUNCH:
    case K2RT_V04_GRAPH_AUX:
        return prepare_launch(s, pd, in->id, in->args, in->arg_count,
                              &out->operation.launch.program, out->operation.launch.packed);
    case K2RT_V04_GRAPH_MATRIX:
#ifdef K2RT_ENABLE_XDNN_MATRIX
        rc = check_pd(s, pd, true, true);
        return rc ? rc : prepare_matrix(s, pd, in->args, in->arg_count, &out->operation.matrix);
#else
        return K2RT_UNSUPPORTED;
#endif
    case K2RT_V04_GRAPH_COPY:
    case GRAPH_COPY_READ:
    case GRAPH_COPY_WRITE:
        if (in->kind != K2RT_V04_GRAPH_COPY && (pd == in->dst_pd || in->bytes > COPY_CHUNK))
            return K2RT_INVALID;
        rc = check_copy(s, pd, in->id, in->offset, in->dst_pd, in->dst_id, in->dst_offset, in->bytes, false);
        if (rc) return rc;
        out->operation.copy.dst_pd = in->dst_pd;
        out->operation.copy.id = in->id;
        out->operation.copy.offset = in->offset;
        out->operation.copy.dst_id = in->dst_id;
        out->operation.copy.dst_offset = in->dst_offset;
        out->operation.copy.bytes = in->bytes;
        return 0;
    case K2RT_V04_GRAPH_WAIT:
        return check_pd(s, pd, true, false);
    default:
        return K2RT_INVALID;
    }
}

static bool same_bridge(const replay_command *read, const replay_command *write) {
    const graph_copy *a = &read->operation.copy, *b = &write->operation.copy;
    return read->pd == write->pd && a->dst_pd == b->dst_pd && a->id == b->id &&
           a->offset == b->offset && a->dst_id == b->dst_id && a->dst_offset == b->dst_offset &&
           a->bytes == b->bytes;
}

typedef struct {
    uint64_t allocation, start, end;
    size_t index;
    uint32_t pd;
    bool auxiliary;
} graph_range;

static int compare_ranges(const void *left, const void *right) {
    const graph_range *a = left, *b = right;
    if (a->pd != b->pd) return a->pd < b->pd ? -1 : 1;
    if (a->allocation != b->allocation) return a->allocation < b->allocation ? -1 : 1;
    return (a->start > b->start) - (a->start < b->start);
}

static int check_parallel_graph(const k2rt_v04_graph_command *commands, size_t count,
                                uint32_t *domains, size_t *failed_index) {
    uint32_t active = 0, waited = 0;
    size_t first[K2RT_V04_PDS] = {0};
    size_t pointers = 0;
    for (size_t i = 0; i < count; ++i) {
        const k2rt_v04_graph_command *cmd = &commands[i];
        const uint32_t bit = 1u << cmd->pd;
        if (cmd->kind == K2RT_V04_GRAPH_WAIT && (active & bit) && !(waited & bit)) {
            waited |= bit;
        } else if (!waited && (cmd->kind == K2RT_V04_GRAPH_LAUNCH || cmd->kind == K2RT_V04_GRAPH_AUX)) {
            if (!(active & bit)) first[cmd->pd] = i;
            active |= bit;
            for (size_t a = 0; a < cmd->arg_count; ++a) {
                if (cmd->args[a].kind == K2RT_V04_PTR && ++pointers > SIZE_MAX / sizeof(graph_range))
                    return K2RT_NOMEM;
            }
        } else {
            *failed_index = i;
            return K2RT_INVALID;
        }
    }
    if (waited != active) {
        for (uint32_t pd = 0; pd < K2RT_V04_PDS; ++pd) {
            if ((active & ~waited) & (1u << pd)) {
                *failed_index = first[pd];
                break;
            }
        }
        return K2RT_INVALID;
    }
    *domains = active;
    if (!pointers) return 0;

    graph_range *ranges = malloc(pointers * sizeof(*ranges));
    if (!ranges) return K2RT_NOMEM;
    size_t used = 0;
    for (size_t i = 0; i < count; ++i) {
        const k2rt_v04_graph_command *cmd = &commands[i];
        if (cmd->kind == K2RT_V04_GRAPH_WAIT) continue;
        for (size_t a = 0; a < cmd->arg_count; ++a) {
            const k2rt_v04_arg *arg = &cmd->args[a];
            if (arg->kind != K2RT_V04_PTR) continue;
            ranges[used++] = (graph_range){arg->value, arg->offset, arg->offset + arg->bytes,
                                            i, cmd->pd, cmd->kind == K2RT_V04_GRAPH_AUX};
        }
    }
    qsort(ranges, pointers, sizeof(*ranges), compare_ranges);
    const graph_range *furthest[2] = {NULL, NULL};
    for (size_t i = 0; i < pointers; ++i) {
        const graph_range *range = &ranges[i];
        if (i && (range->pd != ranges[i - 1].pd || range->allocation != ranges[i - 1].allocation))
            furthest[0] = furthest[1] = NULL;
        const graph_range *other = furthest[!range->auxiliary];
        if (other && other->end > range->start) {
            *failed_index = range->index > other->index ? range->index : other->index;
            free(ranges);
            return K2RT_INVALID;
        }
        const graph_range **same = &furthest[range->auxiliary];
        if (!*same || (*same)->end < range->end) *same = range;
    }
    free(ranges);
    return 0;
}

k2rt_status k2rt_v04_graph_prepare(k2rt_v04_session *s, const k2rt_v04_graph_command *commands,
                                   size_t count, uint64_t *id, size_t *failed_index) {
    if (!failed_index) return K2RT_INVALID;
    *failed_index = SIZE_MAX;
    int rc = check_session(s, true);
    if (rc) return rc;
    if (!commands || !id || *id || !count ||
        count > (SIZE_MAX - sizeof(replay_graph)) / sizeof(replay_command) ||
        count > SIZE_MAX / sizeof(*commands)) return K2RT_INVALID;
    replay_graph *graph = malloc(sizeof(*graph) + count * sizeof(graph->commands[0]));
    if (!graph) return K2RT_NOMEM;
    graph->staging = NULL;
    graph->retain_staging = false;
    graph->parallel_domains = 0;
    bool has_aux = false;
    const replay_command *staged_read = NULL;
    size_t staging_bytes = 0;
    for (size_t i = 0; i < count; ++i) {
        replay_command *cmd = &graph->commands[i];
        rc = prepare_command(s, &commands[i], cmd);
        has_aux |= cmd->kind == K2RT_V04_GRAPH_AUX;
        if (!rc && cmd->kind == GRAPH_COPY_READ) {
            if (staged_read) rc = K2RT_INVALID;
            else staged_read = cmd;
        } else if (!rc && cmd->kind == GRAPH_COPY_WRITE) {
            if (!staged_read || !same_bridge(staged_read, cmd)) rc = K2RT_INVALID;
            else {
                staged_read = NULL;
                if (cmd->operation.copy.bytes > staging_bytes) staging_bytes = cmd->operation.copy.bytes;
            }
        } else if (!rc && staged_read) {
            const bool launches_on_source = cmd->pd == staged_read->pd &&
                (cmd->kind == K2RT_V04_GRAPH_LAUNCH || cmd->kind == K2RT_V04_GRAPH_MATRIX);
            const bool waits_on_destination = cmd->kind == K2RT_V04_GRAPH_WAIT &&
                cmd->pd == staged_read->operation.copy.dst_pd;
            if (!launches_on_source && !waits_on_destination) rc = K2RT_INVALID;
        }
        if (rc) {
            *failed_index = i;
            free_graph(graph);
            return rc;
        }
    }
    if (staged_read) {
        *failed_index = (size_t)(staged_read - graph->commands);
        free_graph(graph);
        return K2RT_INVALID;
    }
    if (has_aux) {
        rc = check_parallel_graph(commands, count, &graph->parallel_domains, failed_index);
        if (rc) {
            free_graph(graph);
            return rc;
        }
    }
    if (staging_bytes) {
        graph->staging = malloc(staging_bytes);
        if (!graph->staging) {
            free_graph(graph);
            return K2RT_NOMEM;
        }
    }
#ifdef K2RT_ENABLE_XDNN_MATRIX
    uint32_t initialized = 0;
    for (size_t i = 0; i < count; ++i) {
        const replay_command *cmd = &graph->commands[i];
        if (cmd->kind != K2RT_V04_GRAPH_MATRIX || (initialized & (1u << cmd->pd))) continue;
        rc = validate_matrix_owner(s, cmd->pd);
        if (rc) {
            *failed_index = i;
            free_graph(graph);
            return rc;
        }
        initialized |= 1u << cmd->pd;
    }
#endif
    graph->id = next_graph_id();
    if (!graph->id) {
        free_graph(graph);
        return K2RT_NOMEM;
    }
    graph->count = count;
    graph->next = s->graphs;
    s->graphs = graph;
    *id = graph->id;
    return 0;
}

static int copy_half(k2rt_v04_session *s, replay_graph *graph, const replay_command *cmd) {
    const graph_copy *copy = &cmd->operation.copy;
    const bool reading = cmd->kind == GRAPH_COPY_READ;
    const uint32_t pd = reading ? cmd->pd : copy->dst_pd;
    int rc = check_pd(s, pd, true, true);
    if (!rc) rc = select_owner(s, pd);
    if (rc) return rc;
    if (reading) {
        rc = transfer(s, pd, copy->id, copy->offset, NULL, graph->staging, copy->bytes, false);
    } else {
        rc = transfer(s, pd, copy->dst_id, copy->dst_offset, graph->staging, NULL, copy->bytes, false);
        if (!rc) {
            s->report.copy_bytes += copy->bytes;
#if defined(K2RT_ENABLE_DIRECT15) || defined(K2RT_ENABLE_DIRECT16)
            graph_bridge_count(s, copy->bytes);
#endif
        }
    }
    if (rc) graph->retain_staging = true;
    return rc;
}

static int execute_command(k2rt_v04_session *s, replay_graph *graph, const replay_command *cmd) {
    const uint32_t pd = cmd->pd;
    switch (cmd->kind) {
    case K2RT_V04_GRAPH_LAUNCH:
        return launch_prepared(s, pd, cmd->operation.launch.program, cmd->operation.launch.packed);
    case K2RT_V04_GRAPH_AUX: {
        const int rc = ensure_aux_stream(s, pd);
        return rc ? rc : launch_on_stream(s, pd, s->pd[pd].aux_stream,
                                         cmd->operation.launch.program, cmd->operation.launch.packed);
    }
#ifdef K2RT_ENABLE_XDNN_MATRIX
    case K2RT_V04_GRAPH_MATRIX:
        return matrix_prepared(s, pd, &cmd->operation.matrix);
#endif
    case K2RT_V04_GRAPH_COPY: {
        const uint32_t dst_pd = cmd->operation.copy.dst_pd;
        const int rc = check_pd(s, pd, true, true);
        if (rc) return rc;
        const int dst_rc = check_pd(s, dst_pd, true, true);
        if (dst_rc) return dst_rc;
#if defined(K2RT_ENABLE_DIRECT15) || defined(K2RT_ENABLE_DIRECT16)
        return graph_copy_prepared(s, pd, cmd->operation.copy.id, cmd->operation.copy.offset,
                                   dst_pd, cmd->operation.copy.dst_id, cmd->operation.copy.dst_offset,
                                   cmd->operation.copy.bytes);
#else
        return copy_prepared(s, pd, cmd->operation.copy.id, cmd->operation.copy.offset,
                             dst_pd, cmd->operation.copy.dst_id, cmd->operation.copy.dst_offset,
                             cmd->operation.copy.bytes);
#endif
    }
    case K2RT_V04_GRAPH_WAIT:
        return k2rt_v04_wait(s, pd);
    case GRAPH_COPY_READ:
    case GRAPH_COPY_WRITE:
        return copy_half(s, graph, cmd);
    default:
        return K2RT_INVALID;
    }
}

k2rt_status k2rt_v04_graph_execute(k2rt_v04_session *s, uint64_t id, size_t *failed_index) {
    if (!failed_index) return K2RT_INVALID;
    *failed_index = SIZE_MAX;
    int rc = check_session(s, true);
    if (rc) return rc;
    replay_graph *graph = s->graphs;
    while (graph && graph->id != id) graph = graph->next;
    if (!graph) return K2RT_INVALID;
    if (graph->retain_staging) return K2RT_FAILED;
    if (graph->staging && s->report.pending_mask) return K2RT_BUSY;
    if (graph->parallel_domains & s->report.pending_mask) return K2RT_BUSY;
    for (size_t i = 0; i < graph->count; ++i) {
        rc = execute_command(s, graph, &graph->commands[i]);
        if (rc) {
            *failed_index = i;
#ifdef K2RT_ENABLE_DIRECT16
            if (s->direct16_pending) hold_direct(s, 0, 1, rc);
#endif
            return rc;
        }
    }
#ifdef K2RT_ENABLE_DIRECT16
    direct16_graph_end(s);
#endif
    return 0;
}
