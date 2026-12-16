/* SPDX-License-Identifier: Apache-2.0 */
#include "chain.h"

namespace {
constexpr uint64_t sizes[] = {
    8192, 49152, 256, 16384, 8192, 12582912, 3538944, 262144, 8388608, 2097152,
    9216, 8192, 64, 262144, 1024
};
static_assert(sizeof(sizes) / sizeof(sizes[0]) == K2RT46_GDN_VIEW_COUNT);
static_assert(K2RT_V04_ARGS == 17);

struct Operand {
    uint32_t kind, value;
};
constexpr Operand ptr(uint32_t role) { return {K2RT_V04_PTR, role}; }
constexpr Operand u32(uint32_t value) { return {K2RT_V04_U32, value}; }
struct Launch {
    uint32_t count;
    Operand operands[7];
};
constexpr Launch launches[] = {
    {4, {ptr(K2RT46_GDN_X), ptr(K2RT46_GDN_Q), ptr(K2RT46_GDN_SUMS), ptr(K2RT46_GDN_GAIN)}},
    {6, {ptr(K2RT46_GDN_QKVZ), ptr(K2RT46_GDN_LOW), ptr(K2RT46_GDN_Q), ptr(K2RT46_GDN_META),
         ptr(K2RT46_GDN_SUMS), ptr(K2RT46_GDN_GAIN)}},
    {5, {ptr(K2RT46_GDN_BAW), ptr(K2RT46_GDN_X), ptr(K2RT46_GDN_BA), u32(2048), u32(64)}},
    {5, {ptr(K2RT46_GDN_AQ), ptr(K2RT46_GDN_ASC), ptr(K2RT46_GDN_MID), u32(4096), u32(0)}},
    {7, {ptr(K2RT46_GDN_Y), ptr(K2RT46_GDN_W), ptr(K2RT46_GDN_AQ), u32(4096), u32(2048),
         ptr(K2RT46_GDN_SCALE), ptr(K2RT46_GDN_ASC)}},
};
static_assert(sizeof(launches) / sizeof(launches[0]) == K2RT46_GDN_IMAGE_COUNT);

bool matches_manifest(const char *value) {
    constexpr char expected[] = K2RT46_GDN_IMAGES_SHA256;
    if (!value) return false;
    for (unsigned i = 0; i < sizeof(expected); ++i)
        if (value[i] != expected[i]) return false;
    return true;
}
}

extern "C" int32_t k2rt46_gdn_build_v1(
        const k2rt46_gdn_binding_v1 *binding, const k2rt46_gdn_view_v1 *views, uint32_t view_count,
        uint32_t segment, k2rt_v04_graph_command *out, uint32_t out_capacity) {
    uint32_t first, count;
    switch (segment) {
    case K2RT46_GDN_FRONT: first = K2RT46_GDN_ENC; count = K2RT46_GDN_FRONT_COUNT; break;
    case K2RT46_GDN_BACK: first = K2RT46_GDN_QUANT; count = K2RT46_GDN_BACK_COUNT; break;
    default: return K2RT41_INVALID;
    }
    if (!binding || binding->size != sizeof(*binding) || binding->pd >= K2RT_V04_PDS ||
        !views || view_count != K2RT46_GDN_VIEW_COUNT || !out || out_capacity < count ||
        !matches_manifest(binding->manifest_sha256))
        return K2RT41_INVALID;
    for (unsigned i = 0; i < K2RT46_GDN_IMAGE_COUNT; ++i) {
        if (!binding->kernels[i]) return K2RT41_INVALID;
        for (unsigned j = 0; j < i; ++j)
            if (binding->kernels[i] == binding->kernels[j]) return K2RT41_INVALID;
    }

    const k2rt46_gdn_view_v1 *roles[K2RT46_GDN_VIEW_COUNT]{};
    for (unsigned i = 0; i < view_count; ++i) {
        const auto &v = views[i];
        if (v.size != sizeof(v) || v.role >= K2RT46_GDN_VIEW_COUNT || roles[v.role] ||
            v.pd != binding->pd || v.reserved || !v.id || v.bytes != sizes[v.role] ||
            v.offset % 256 || v.bytes > v.allocation_bytes || v.offset > v.allocation_bytes - v.bytes)
            return K2RT41_INVALID;
        const auto end = v.offset + v.bytes;
        for (unsigned j = 0; j < i; ++j) {
            const auto &prior = views[j];
            if (v.id == prior.id &&
                (v.allocation_bytes != prior.allocation_bytes ||
                 (v.offset < prior.offset + prior.bytes && prior.offset < end)))
                return K2RT41_INVALID;
        }
        roles[v.role] = &v;
    }

    // Stage the exact segment before publishing it to the caller's graph slots.
    k2rt_v04_graph_command records[K2RT46_GDN_FRONT_COUNT]{};
    for (unsigned i = 0; i < count; ++i) {
        const auto index = first + i;
        const auto &spec = launches[index];
        auto &cmd = records[i];
        cmd.kind = K2RT_V04_GRAPH_LAUNCH;
        cmd.pd = binding->pd;
        cmd.id = binding->kernels[index];
        cmd.arg_count = spec.count;
        for (unsigned j = 0; j < spec.count; ++j) {
            const auto operand = spec.operands[j];
            auto &arg = cmd.args[j];
            arg.kind = operand.kind;
            if (operand.kind == K2RT_V04_PTR) {
                const auto &v = *roles[operand.value];
                arg.value = v.id;
                arg.offset = v.offset;
                arg.bytes = v.bytes;
            } else {
                arg.value = operand.value;
            }
        }
    }
    for (unsigned i = 0; i < count; ++i) out[i] = records[i];
    return K2RT41_OK;
}
