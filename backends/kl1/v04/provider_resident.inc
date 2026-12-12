/* Included by provider.c. Registered code and its original stream remain
 * owned by this process, under one admitted grant and one opening thread. */
enum { MODE_LEGACY = 1, MODE_RESIDENT, MODE_SDNN = 4, MODE_MIXED = 8 };
static atomic_uint provider_mode;
static atomic_int resident_process;
static _Thread_local bool opening_thread;
static struct {
    pthread_mutex_t lock;
    atomic_bool poisoned;
    bool active;
    void *module;
    pthread_t thread;
    size_t count;
    k2rt_v04_grant grants[K2RT_V04_PDS];
    resident_domain pd[K2RT_V04_PDS];
    int32_t (*destroy_stream)(void*);
    uint64_t next_kernel;
} resident_pool = {.lock = PTHREAD_MUTEX_INITIALIZER};

static bool grants_match(const k2rt_v04_grant *a, const k2rt_v04_grant *b) {
    return a->pd == b->pd && a->ordinal == b->ordinal && a->generation == b->generation &&
           a->pci == b->pci && a->model == b->model;
}

static int enter_resident(const k2rt_v04_grant *grants, size_t count) {
    int process = 0;
    const int self = getpid();
    if (!atomic_compare_exchange_strong(&resident_process, &process, self) && process != self)
        return K2RT_OWNER;
    if (pthread_mutex_lock(&resident_pool.lock)) return K2RT_OWNER;
    int rc = 0;
    if (resident_pool.module) {
        if (!opening_thread || !pthread_equal(resident_pool.thread, pthread_self()) || resident_pool.count != count)
            rc = K2RT_OWNER;
        for (size_t i = 0; !rc && i < count; ++i)
            if (!grants_match(&resident_pool.grants[grants[i].pd], &grants[i])) rc = K2RT_OWNER;
        if (!rc && atomic_load(&resident_pool.poisoned)) rc = K2RT_FAILED;
        if (!rc && resident_pool.active) rc = K2RT_BUSY;
    } else {
        Dl_info info;
        /* The Rust code owner holds callbacks in this DSO. Keep a load
         * reference even if a caller drops its own handle between models. */
        if (dladdr(&resident_pool, &info) && info.dli_fname)
            resident_pool.module = dlopen(info.dli_fname, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
        if (!resident_pool.module) rc = K2RT_UNSUPPORTED;
        if (!rc) {
            opening_thread = true;
            resident_pool.thread = pthread_self();
            resident_pool.count = count;
            for (size_t i = 0; i < count; ++i) resident_pool.grants[grants[i].pd] = grants[i];
        }
    }
    if (!rc) resident_pool.active = true;
    pthread_mutex_unlock(&resident_pool.lock);
    return rc;
}

static int configure_lifetime(k2rt_v04_session *s, const k2rt_v04_grant *grants, size_t count) {
    const char *flag = getenv("K2RT_V04_RESIDENT_IMAGES");
    const unsigned lifetime = flag && !strcmp(flag, "1") ? MODE_RESIDENT : MODE_LEGACY;
    const char *engine = getenv("K2RT_V04_ENABLE_SDNN");
    const bool sdnn = engine && !strcmp(engine, "1");
    const char *mixed_flag = getenv("K2RT_V04_MIXED_ENGINES");
    const bool mixed = mixed_flag && !strcmp(mixed_flag, "1");
    if (mixed && (!sdnn || lifetime != MODE_RESIDENT)) return K2RT_UNSUPPORTED;
#ifndef K2RT_ENABLE_SDNN_BIND
    if (sdnn) return K2RT_UNSUPPORTED;
#endif
    /* XRE registrations can survive a session. Keep the engine mode and
     * lifetime fixed together from the first admitted open in the process. */
    const unsigned requested = lifetime | (sdnn ? MODE_SDNN : 0) | (mixed ? MODE_MIXED : 0);
    unsigned mode = 0;
    if (!atomic_compare_exchange_strong(&provider_mode, &mode, requested) && mode != requested)
        return K2RT_OWNER;
    s->resident = lifetime == MODE_RESIDENT;
    s->sdnn = sdnn;
    s->mixed = mixed;
    const char *trace = getenv("K2RT_V04_RESIDENT_TRACE");
    s->resident_trace = s->resident && trace && !strcmp(trace, "1");
    return s->resident ? enter_resident(grants, count) : 0;
}

static void leave_resident(void) {
    pthread_mutex_lock(&resident_pool.lock);
    resident_pool.active = false;
    pthread_mutex_unlock(&resident_pool.lock);
}

static int32_t detach_stream(void *user) {
    k2rt_v03_archived_pd *pd = user;
    if (!pd->available || !pthread_equal(pd->thread, pthread_self())) return K2RT_OWNER;
    if (pd->copy_uncertain || pd->allocation_uncertain) return K2RT_BUSY;
    pd->available = false;
    pd->grant.stream = NULL;
    return 0;
}

static int32_t close_model_stream(void *user) {
    k2rt_v03_archived_pd *pd = user;
    if (resident_pool.pd[pd->grant.pd].stream == pd->grant.stream)
        return detach_stream(user);
    return resident_pool.destroy_stream(user);
}

static int open_image_owner(k2rt_v04_session *s, uint32_t pd) {
    resident_domain *r = &resident_pool.pd[pd];
    if (r->image_owner) return 0;
    const k2rt_v03_archived_grant *grant = &s->adapter.pd[pd].grant;
    k2rt_v03_domains domains = {0};
    k2rt_backend_v1 backend = {0};
    r->adapter = (k2rt_v03_archived_owner){0};
    int rc = k2rt_v03_archived_owner_init(&r->adapter, grant, 1, &domains);
    if (!rc) rc = k2rt_v03_archived_owner_backend(&r->adapter, pd, &backend);
    backend.destroy = detach_stream;
    return rc ? rc : s->buffers.open(&backend, &r->image_owner);
}

static k2rt_context *transfer_owner(const k2rt_v04_session *s, uint32_t pd, bool code) {
    return s->resident && code ? resident_pool.pd[pd].image_owner : s->pd[pd].owner;
}

static bool image_matches(const resident_image *r, const k2rt_v04_image *image, size_t bytes, bool sdnn) {
    return r->sdnn == sdnn && r->bytes == bytes && !strcmp(r->sha256, image->sha256) && r->pc == image->pc &&
           r->clusters == image->clusters && r->cores == image->cores &&
           r->arg_count == image->arg_count && !memcmp(r->kinds, image->kinds, image->arg_count);
}

static void retain_image(resident_domain *r, resident_image *entry, XPUStream stream, char *symbol,
                         const k2rt_v04_image *image, size_t bytes, uint32_t extent, bool sdnn) {
    r->stream = stream;
    r->count++;
    r->bytes += extent;
    *entry = (resident_image){.symbol = symbol, .bytes = bytes, .sdnn = sdnn, .pc = image->pc,
        .clusters = image->clusters, .cores = image->cores, .arg_count = image->arg_count};
    memcpy(entry->sha256, image->sha256, sizeof(entry->sha256));
    memcpy(entry->kinds, image->kinds, image->arg_count);
}
