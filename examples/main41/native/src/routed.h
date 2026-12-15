// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "adapter.h"
#include "dispatch42_mode.h"

#include <algorithm>
#include <array>
#include <cstring>

namespace main42 {

namespace submit = k2rt41::submit19;
using RoutedViews = std::array<main41::View, K2RT41_IQ2S_VIEWS>;
using RoutedKernels = std::array<k2rt41_iq2s_kernel_v1, K2RT41_IQ2S_KERNELS>;
using Descriptors = std::array<k2rt41_view_v1, K2RT41_IQ2S_VIEWS>;

// X and coefficients have been validated and staged by the opening-thread owner.
// All writes are private to this invocation until the status and Y checks finish.
struct RoutedContext {
    RoutedViews physical;
    main41::View gu1;
    Descriptors descriptors{};
    const RoutedKernels *images;
    const std::array<uint32_t, K2RT41_IQ2S_TOP> *route;
    const char *manifest;
    uint64_t owner, generation, stream, write_id;
    uint32_t pd;
    bool halfbound;
    bool reserved = false, publishable = false, quarantined = false;

    void describe(const k2rt41_iq2s_view_spec_v1 *spec) noexcept {
        for (size_t i = 0; i < descriptors.size(); ++i) {
            const auto &p = physical[i];
            const auto &d = spec[i];
            // GU is a logical bank with two checked physical halves. A synthetic
            // allocation identity never becomes a provider argument.
            const bool gu = i == K2RT41_IQ2S_GU_BANK;
            descriptors[i] = {sizeof(k2rt41_view_v1), pd, K2RT41_HBM, d.access,
                              owner, generation, gu ? UINT64_MAX : p.id, write_id, gu ? 0 : p.offset,
                              d.bytes, d.name, d.dtype, d.layout, d.rank, 256, d.dims, d.strides};
        }
    }

    static int32_t verify(void *ptr, const k2rt41_iq2s_plan_v1 *plan) noexcept {
        const auto &c = *static_cast<const RoutedContext *>(ptr);
        if (!plan || c.reserved || c.publishable || c.quarantined || plan->owner != c.owner ||
            plan->generation != c.generation || plan->pd != c.pd || plan->stream != c.stream ||
            plan->views != c.descriptors.data() || plan->kernels != c.images->data() ||
            !plan->manifest_sha256 || std::strcmp(c.manifest, plan->manifest_sha256) ||
            !std::equal(c.route->begin(), c.route->end(), plan->experts)) return K2RT41_INVALID;
        const auto &gu0 = c.physical[K2RT41_IQ2S_GU_BANK];
        if (!gu0.bytes || gu0.bytes != c.gu1.bytes || 2 * gu0.bytes != plan->views[K2RT41_IQ2S_GU_BANK].bytes ||
            (!c.halfbound && std::strcmp(c.images->at(K2RT41_IQ2S_FOLD).raw_sha256,
                k2rt41_iq2s_fast_specs_v1()[K2RT41_IQ2S_FOLD].raw_sha256) == 0)) return K2RT41_INVALID;
        auto valid = [](const main41::View &v) {
            return v.id && v.id != UINT64_MAX && !(v.offset % 256) && v.bytes && v.bytes <= UINT64_MAX - v.offset;
        };
        auto disjoint = [](const main41::View &a, const main41::View &b) {
            return a.id != b.id || a.offset + a.bytes <= b.offset || b.offset + b.bytes <= a.offset;
        };
        if (!valid(c.gu1)) return K2RT41_INVALID;
        for (size_t i = 0; i < c.physical.size(); ++i) {
            const auto &v = c.physical[i];
            if (!valid(v) || !disjoint(v, c.gu1) ||
                (i != K2RT41_IQ2S_GU_BANK && v.bytes != c.descriptors[i].bytes)) return K2RT41_INVALID;
            for (size_t j = 0; j < i; ++j)
                if (!disjoint(v, c.physical[j])) return K2RT41_INVALID;
        }
        return K2RT41_OK;
    }

    static int32_t resolve(void *ptr, const k2rt41_view_v1 *v, submit::Span *out) noexcept {
        const auto &c = *static_cast<const RoutedContext *>(ptr);
        for (size_t i = 0; i < c.descriptors.size(); ++i) {
            if (v != &c.descriptors[i]) continue;
            *out = {c.physical[i].id, c.physical[i].offset};
            return K2RT41_OK;
        }
        return K2RT41_INVALID;
    }

    static int32_t reserve(void *ptr, const k2rt41_iq2s_plan_v1 *plan, const submit::Span *spans,
                           submit::Reservation *out) noexcept {
        auto &c = *static_cast<RoutedContext *>(ptr);
        if (!spans || !out || verify(ptr, plan) != K2RT41_OK) return K2RT41_INVALID;
        for (size_t i = 0; i < c.descriptors.size(); ++i) {
            submit::Span expected{};
            if (resolve(ptr, &plan->views[i], &expected) != K2RT41_OK || spans[i].id != expected.id ||
                spans[i].offset != expected.offset) return K2RT41_INVALID;
        }
        *out = {c.write_id, c.write_id};
        c.reserved = true;
        return K2RT41_OK;
    }

    static int32_t finish(void *ptr, const submit::Reservation *r, submit::Disposition why,
                          const submit::Evidence *e) noexcept {
        auto &c = *static_cast<RoutedContext *>(ptr);
        if (!c.reserved || !r || r->ticket != c.write_id || r->write_id != c.write_id || !e) return K2RT41_FAILED;
        c.reserved = false;
        c.quarantined = why == submit::Disposition::quarantine || !e->retired;
        c.publishable = why == submit::Disposition::publishable && !c.quarantined;
        return K2RT41_OK;
    }
};

}  // namespace main42
