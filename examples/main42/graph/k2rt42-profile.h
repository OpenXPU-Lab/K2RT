// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef __linux__
#include <sys/resource.h>
#endif

// Worker zero records wall time around existing CPU barriers. Buckets are
// published once per CPU graph, including each fused group under its first op.
enum { K2RT42_LAYERS = 40, K2RT42_EXPERTS = 256, K2RT42_UNASSIGNED = 40 };

struct k2rt42_bucket {
    uint64_t count;
    uint64_t fused;
    int64_t us;
};

struct k2rt42_embedding {
    uint64_t count;
    uint64_t rows;
    uint64_t weight_bytes;
    int64_t us;
    int64_t max_us;
    long minor;
    long major;
    unsigned fault_samples;
};

struct k2rt42_usage {
    long minor;
    long major;
    bool valid;
};

struct k2rt42_histogram {
    uint64_t rows;
    uint64_t rejected;
    uint64_t hits[K2RT42_EXPERTS];
};

struct k2rt42_profile {
    struct k2rt42_bucket ops[K2RT42_LAYERS + 1][GGML_OP_COUNT];
    struct k2rt42_embedding embeddings[2]; // token, PLE
    struct k2rt42_histogram routes[K2RT42_LAYERS];
};

static bool k2rt42_flag(const char * name) {
    const char * value = getenv(name);
    return value && strcmp(value, "1") == 0;
}

static int k2rt42_layer(const char * name) {
    const char * suffix = strrchr(name, '-');
    if (!suffix || suffix[1] < '0' || suffix[1] > '9') {
        return K2RT42_UNASSIGNED;
    }
    int result = suffix[1] - '0';
    if (suffix[2] >= '0' && suffix[2] <= '9' && suffix[3] == '\0') {
        result = 10 * result + (suffix[2] - '0');
    } else if (suffix[2] != '\0') {
        return K2RT42_UNASSIGNED;
    }
    return result < K2RT42_LAYERS ? result : K2RT42_UNASSIGNED;
}

static struct k2rt42_embedding * k2rt42_embedding_op(struct k2rt42_profile * profile,
                                                      const struct ggml_tensor * node) {
    if (node->op != GGML_OP_GET_ROWS || !node->src[0]) {
        return NULL;
    }
    const char * weight = node->src[0]->name;
    if (strcmp(weight, "token_embd.weight") == 0) {
        return &profile->embeddings[0];
    }
    if (strcmp(weight, "per_layer_token_embd.weight") == 0) {
        return &profile->embeddings[1];
    }
    return NULL;
}

static struct k2rt42_usage k2rt42_usage(void) {
    struct k2rt42_usage out = {0};
#ifdef __linux__
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        out = (struct k2rt42_usage) {usage.ru_minflt, usage.ru_majflt, true};
    }
#endif
    return out;
}

static void k2rt42_note_embedding(struct k2rt42_embedding * bucket, const struct ggml_tensor * node,
                                  int64_t elapsed_us, struct k2rt42_usage before) {
    const uint64_t rows = (uint64_t) ggml_nelements(node->src[1]);
    ++bucket->count;
    bucket->rows += rows;
    bucket->weight_bytes += rows * ggml_row_size(node->src[0]->type, node->src[0]->ne[0]);
    bucket->us += elapsed_us;
    bucket->max_us = elapsed_us > bucket->max_us ? elapsed_us : bucket->max_us;
    const struct k2rt42_usage after = k2rt42_usage();
    if (before.valid && after.valid && after.minor >= before.minor && after.major >= before.major) {
        bucket->minor += after.minor - before.minor;
        bucket->major += after.major - before.major;
        ++bucket->fault_samples;
    }
}

static void k2rt42_note_route(struct k2rt42_profile * profile, const struct ggml_tensor * node) {
    const char prefix[] = "ffn_moe_topk-";
    if (strncmp(node->name, prefix, sizeof(prefix) - 1) != 0) {
        return;
    }
    const int layer = k2rt42_layer(node->name);
    if (layer == K2RT42_UNASSIGNED) {
        return;
    }
    struct k2rt42_histogram * hist = &profile->routes[layer];
    if (node->type != GGML_TYPE_I32 || node->ne[0] != 8 || node->ne[2] != 1 || node->ne[3] != 1 ||
        node->nb[0] != sizeof(int32_t) || node->nb[1] < 8 * sizeof(int32_t) || !node->data ||
        !node->buffer || !ggml_backend_buffer_is_host(node->buffer)) {
        ++hist->rejected;
        return;
    }
    const uintptr_t base = (uintptr_t) ggml_backend_buffer_get_base(node->buffer);
    const uintptr_t data = (uintptr_t) node->data;
    const size_t capacity = ggml_backend_buffer_get_size(node->buffer);
    if (!base || data < base || data - base > capacity || ggml_nbytes(node) > capacity - (data - base)) {
        ++hist->rejected;
        return;
    }
    for (int64_t row = 0; row < node->ne[1]; ++row) {
        int32_t ids[8];
        memcpy(ids, (const char *) node->data + row * node->nb[1], sizeof(ids));
        bool valid = true;
        for (size_t i = 0; i < 8; ++i) {
            if (ids[i] < 0 || ids[i] >= K2RT42_EXPERTS) {
                valid = false;
            }
            for (size_t j = 0; j < i; ++j) {
                valid = valid && ids[i] != ids[j];
            }
        }
        if (valid) {
            ++hist->rows;
            for (size_t i = 0; i < 8; ++i) {
                ++hist->hits[ids[i]];
            }
        } else {
            ++hist->rejected;
        }
    }
}

static void k2rt42_print(const struct k2rt42_profile * profile, uint64_t graph) {
    for (int layer = 0; layer <= K2RT42_LAYERS; ++layer) {
        for (int op = 0; op < GGML_OP_COUNT; ++op) {
            const struct k2rt42_bucket * bucket = &profile->ops[layer][op];
            if (bucket->count) {
                fprintf(stderr, "K2RT42_OPS graph=%" PRIu64 " layer=%d op=%s count=%" PRIu64
                        " fused=%" PRIu64 " wall_us=%" PRId64 "\n", graph, layer == K2RT42_UNASSIGNED ? -1 : layer,
                        ggml_op_name((enum ggml_op) op), bucket->count, bucket->fused, bucket->us);
            }
        }
    }
    for (int i = 0; i < 2; ++i) {
        const struct k2rt42_embedding * bucket = &profile->embeddings[i];
        if (bucket->count) {
            fprintf(stderr, "K2RT42_EMBED graph=%" PRIu64 " kind=%s count=%" PRIu64 " rows=%" PRIu64
                    " logical_weight_bytes=%" PRIu64 " wall_us=%" PRId64 " max_us=%" PRId64
                    " process_minor_faults=%ld process_major_faults=%ld fault_samples=%u\n",
                    graph, i == 0 ? "token" : "ple", bucket->count, bucket->rows, bucket->weight_bytes,
                    bucket->us, bucket->max_us, bucket->minor, bucket->major, bucket->fault_samples);
        }
    }
    for (int layer = 0; layer < K2RT42_LAYERS; ++layer) {
        const struct k2rt42_histogram * hist = &profile->routes[layer];
        if (!(hist->rows || hist->rejected)) {
            continue;
        }
        fprintf(stderr, "K2RT42_ROUTES graph=%" PRIu64 " layer=%d rows=%" PRIu64 " rejected=%" PRIu64 " hits=",
                graph, layer, hist->rows, hist->rejected);
        const char * separator = "";
        for (int expert = 0; expert < K2RT42_EXPERTS; ++expert) {
            if (hist->hits[expert]) {
                fprintf(stderr, "%s%d:%" PRIu64, separator, expert, hist->hits[expert]);
                separator = ",";
            }
        }
        fputc('\n', stderr);
    }
}
