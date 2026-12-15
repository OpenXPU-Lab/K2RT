/* SPDX-License-Identifier: Apache-2.0 */
#include "k2rt41_iq2s.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <limits>

namespace {
constexpr uint32_t r = K2RT41_READ, w = K2RT41_WRITE, rw = r | w;
constexpr uint32_t top = K2RT41_IQ2S_TOP, experts = K2RT41_IQ2S_EXPERT_COUNT;
constexpr uint64_t gu_raw = 671744, down_raw = 335872;
constexpr uint64_t alignment = 256, block_bytes = 64;

constexpr k2rt41_iq2s_view_spec_v1 specs[] = {
    {"x", "f32", "dense", r, 1, 8192, {2048}, {4}},
    {"coeff", "f32", "top8-order-padded64", r, 1, 64, {top}, {4}},
    {"rom", "u8", "iq2_s.decode16.rom8256", r, 1, 8256, {8256}, {1}},
    {"gu_bank", "u8", "iq2_s.id18r.expert-major.gate-up", r, 2, experts * gu_raw, {experts, gu_raw}, {gu_raw, 1}},
    {"down_bank", "u8", "iq2_s.id18r.expert-major.down", r, 2, experts * down_raw, {experts, down_raw}, {down_raw, 1}},
    {"gu_q", "i8", "iq2_s.k64.sparse-four-k16", rw, 3, 65536, {32, 32, 64}, {2048, 64, 1}},
    {"gu_da", "f32", "iq2_s.q8_k.da-stride256", rw, 2, 256, {1, 64}, {256, 4}},
    {"gu_status", "u32", "iq2_s.encode17p.status64", rw, 2, 64, {1, 16}, {64, 4}},
    {"gu_w", "i8", "iq2_s.n32-k64-rowmajor", rw, 5, 16777216, {top, 32, 32, 32, 64}, {2097152, 65536, 2048, 64, 1}},
    {"gu_p", "f32", "iq2_s.n32-k64-four-k16", rw, 5, 4194304, {top, 32, 32, 4, 32}, {524288, 16384, 512, 128, 4}},
    {"pairs", "f32", "top8-order.gate-up", rw, 2, 32768, {top, 1024}, {4096, 4}},
    {"h", "f32", "top8-order.dense", rw, 2, 16384, {top, 512}, {2048, 4}},
    {"down_q", "i8", "iq2_s.k64.sparse-four-k16", rw, 4, 131072, {top, 8, 32, 64}, {16384, 2048, 64, 1}},
    {"down_da", "f32", "iq2_s.q8_k.da-stride256", rw, 2, 2048, {top, 64}, {256, 4}},
    {"down_status", "u32", "iq2_s.encode17p.status64", rw, 2, 512, {top, 16}, {64, 4}},
    {"down_w", "i8", "iq2_s.n32-k64-rowmajor", rw, 5, 8388608, {top, 64, 8, 32, 64}, {1048576, 16384, 2048, 64, 1}},
    {"down_p", "f32", "iq2_s.n32-k64-four-k16", rw, 5, 2097152, {top, 64, 8, 4, 32}, {262144, 4096, 512, 128, 4}},
    {"down", "f32", "top8-order.dense", rw, 2, 65536, {top, 2048}, {8192, 4}},
    {"y", "f32", "dense", w, 1, 8192, {2048}, {4}},
};
static_assert(std::size(specs) == K2RT41_IQ2S_VIEWS);

constexpr k2rt41_iq2s_kernel_v1 pin[] = {
    {0, "k2rt_hpc_iq2s_encode17", "06dd2aa1942dcea63b067327490c9f460477a2921dfd4b1369bd9f4857324b41",
     "a0569c26fd7d67642677a3f2e34564eb9c82f539893154f4b7d3a49edc72edc1",
     "c552b174cc7ffa8633965b8806afa64705adbf6712adee35ca2e81f879b41607", K2RT41_IQ2S_CL, 4, 16, 0, 5728, 5760, 256},
    {0, "k2rt_hpc_iq2s_decode16", "00ad338a7d7d466825c6572641e1dee494dcde68195c59a46ebaa31f0dc7ab79",
     "2aca693855f34aa6b84aa975227d704baf8631833008ee0b330451784f2ebd1b",
     "aa97c750bdba0b1bd7e463c5dee08b4bbe370761c93c06161d5baba285ef4bb7", K2RT41_IQ2S_CL, 4, 16, 0, 3628, 3648, 0},
    {0, "k2rt_hpc_iq2s_mac17", "7a99d32758f29074c097c9596510f1def4f3d90e488482f634d6666330a628fe",
     "e2aba5ae0fba1b0469605ea6ddf18f316599b3cf51222dbd24dbaf604dfbabad",
     "f2270f48e1d4a660612a3a32ffa411dff8ba0fd7fc98eb01da7729a05a87ae44", K2RT41_IQ2S_SDNN, 4, 1, 0, 2420, 2560, 0},
    {0, "k2rt_hpc_iq2s_fold17", "031145ecb83e1ce7f26c651d6612b457e5df8f8e04a38e49225dc78211eff40f",
     "0c71f614f939c0ca189b01d093402ac803e4d9338c37d05ac781f358bce57d65",
     "9ad4e5958f52cba75cf79d8c300a8284f76bf2e2551235031ac11c43ef1adefb", K2RT41_IQ2S_CL, 4, 16, 0, 7540, 7552, 0},
    {0, "k2rt_hpc_moe_combine", "8f6999bd58911841980627ae2a5230538fc052f3a2bfe5ed4de8d3249eadbbd4",
     "c04785ee55b24841edfe10e4a98fade99fac29c8c891a818c5a7d5ef9b61f987",
     "9a527bfd1315b0d823d38e5f802bdf0a51ee4495214a8a7ca7fb0f5a8acde700", K2RT41_IQ2S_CL, 4, 16, 0, 3024, 3072, 0},
};
constexpr k2rt41_iq2s_kernel_v1 simd_pin[] = {
    pin[0], pin[1], pin[2],
    {0, "k2rt_hpc_iq2s_fold20", "2e81e42453056f30890db47478c38a015b1ddaa9604f4b644cd0ef74cd10ea6e",
     "057bed8fce9e9501b2932396758702666f2289200f312762bf9a77f80fb92243",
     "500426598e6adc74df0d68652191905feb31cd995802724d28f5498ebd7ab7ee", K2RT41_IQ2S_CL, 4, 16, 0, 8976, 9088, 0},
    pin[4],
};
static_assert(std::size(simd_pin) == K2RT41_IQ2S_KERNELS);
constexpr k2rt41_iq2s_kernel_v1 fast_pin[] = {
    pin[0], pin[1], pin[2],
    {0, "k2rt_hpc_iq2s_fold21", "e8a298fa2dc682a54f829b96af7f05c9c8905e947e00a6d46ea13a6055aa64b9",
     "5698e0092f53a6fffb9df9fb309416e5e6c83a59d92fd5fa561d33f8d7d177d8",
     "3fbe104a9ffb7e8f567c2c64233411fa8d2fdea9c9a74537325bd05d1b63f04d", K2RT41_IQ2S_CL, 4, 16, 0, 5228, 5248, 0},
    pin[4],
};
static_assert(std::size(fast_pin) == K2RT41_IQ2S_KERNELS);
constexpr auto xxs_specs = [] {
    std::array<k2rt41_iq2s_view_spec_v1, K2RT41_IQ2S_VIEWS> result{};
    for (size_t i = 0; i < result.size(); ++i) result[i] = specs[i];
    result[K2RT41_IQ2S_ROM] = {"rom", "u8", "iq3_xxs.decode21.rom1216", r, 1, 1216, {1216}, {1}};
    result[K2RT41_IQ2S_GU_BANK] = {"gu_bank", "u8", "iq3_xxs.tile98.expert-major.gate-up", r, 2,
                                    experts * 802816u, {experts, 802816}, {802816, 1}};
    result[K2RT41_IQ2S_DOWN_BANK] = {"down_bank", "u8", "iq3_xxs.tile98.expert-major.down", r, 2,
                                      experts * 401408u, {experts, 401408}, {401408, 1}};
    return result;
}();

constexpr k2rt41_iq2s_kernel_v1 xxs_pin[] = {
    pin[0],
    {0, "k2rt_hpc_iq3xxs_decode21", "fa252d1a7e82bcac3318a94e4b9759e2d00ab527996de0176546ca88c1e16f48",
     "f034c4897158640a60bff0b0382486832009ecd4bee021d99b9ce9d3831fc30b",
     "a1bf875d05dae380bbe95dce58ab051900bacd574ef9b5f99db86445a302be02", K2RT41_IQ2S_CL, 4, 16, 0, 3228, 3264, 0},
    pin[2],
    {0, "k2rt_hpc_iq3xxs_fold21", "343c571e26ee5ad1ed1eefd361b55e1d3bc9ea39e54529e5ae762f15cc682bac",
     "2876b710a3c8735eebc2ef55121339ea6b646e632681f47feff94e771754ca0c",
     "343c571e26ee5ad1ed1eefd361b55e1d3bc9ea39e54529e5ae762f15cc682bac", K2RT41_IQ2S_CL, 4, 16, 0, 7744, 7744, 0},
    pin[4],
};
static_assert(std::size(xxs_pin) == K2RT41_IQ2S_KERNELS);
static_assert(std::size(pin) == K2RT41_IQ2S_KERNELS);

bool equals(const char *actual, const char *expected) noexcept {
    return actual && expected && std::strcmp(actual, expected) == 0;
}

bool hash(const char *s) noexcept {
    if (!s) return false;
    bool nonzero = false;
    for (uint32_t i = 0; i < 64; ++i) {
        const auto c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
        nonzero |= c != '0';
    }
    return nonzero && s[64] == '\0';
}

bool kernels(const k2rt41_iq2s_borrow_v1 &borrow, const k2rt41_iq2s_kernel_v1 *expected) noexcept {
    if (!borrow.kernels || borrow.kernel_count != K2RT41_IQ2S_KERNELS) return false;
    for (uint32_t i = 0; i < K2RT41_IQ2S_KERNELS; ++i) {
        const auto &a = borrow.kernels[i];
        const auto &e = expected[i];
        if (!a.binding || !equals(a.symbol, e.symbol) || a.engine != e.engine || a.clusters != e.clusters ||
            a.cores != e.cores || a.pc != e.pc || a.scale_row_bytes != e.scale_row_bytes || !equals(a.raw_sha256, e.raw_sha256) ||
            !equals(a.elf_sha256, e.elf_sha256) || !equals(a.loader_sha256, e.loader_sha256) || a.raw_bytes != e.raw_bytes ||
            a.loader_bytes != e.loader_bytes) return false;
        for (uint32_t j = 0; j < i; ++j) {
            if (a.binding == borrow.kernels[j].binding) return false;
        }
    }
    return true;
}

bool views(const k2rt41_iq2s_borrow_v1 &borrow, const k2rt41_request_v1 &request,
           const k2rt41_iq2s_view_spec_v1 *layout) noexcept {
    if (request.count != K2RT41_IQ2S_VIEWS || !request.views) return false;
    for (uint32_t i = 0; i < request.count; ++i) {
        const auto &a = request.views[i];
        const auto &e = layout[i];
        if (a.size != sizeof(a) || a.owner != borrow.owner || a.generation != borrow.generation || a.pd != borrow.pd ||
            a.pool != K2RT41_HBM || a.access != e.access || !a.allocation || !a.write_id || a.bytes != e.bytes ||
            a.offset > std::numeric_limits<uint64_t>::max() - a.bytes || a.alignment < alignment ||
            (a.alignment & (a.alignment - 1)) || a.offset % a.alignment || a.rank != e.rank ||
            !equals(a.name, e.name) || !equals(a.dtype, e.dtype) || !equals(a.layout, e.layout) ||
            !a.dims || !a.byte_strides || !std::equal(e.dims, e.dims + e.rank, a.dims) ||
            !std::equal(e.strides, e.strides + e.rank, a.byte_strides)) return false;
        for (uint32_t j = 0; j < i; ++j) {
            const auto &b = request.views[j];
            if (a.allocation == b.allocation && a.offset < b.offset + b.bytes && b.offset < a.offset + a.bytes) return false;
        }
    }
    return true;
}

k2rt41_iq2s_arg_v1 view(uint32_t id, uint32_t access, uint64_t offset = 0, uint64_t bytes = 0) noexcept {
    return {K2RT41_IQ2S_VIEW_ARG, id, access, 0, offset, bytes ? bytes : specs[id].bytes};
}

k2rt41_iq2s_arg_v1 scalar(uint32_t value) noexcept {
    return {K2RT41_IQ2S_U32_ARG, 0, 0, value, 0, 0};
}

void append(k2rt41_iq2s_plan_v1 &p, uint32_t kernel, uint32_t expert,
            std::initializer_list<k2rt41_iq2s_arg_v1> args) noexcept {
    auto &c = p.commands[p.count];
    c.kernel = kernel;
    c.argc = static_cast<uint32_t>(args.size());
    c.expert = expert;
    c.dependency = p.count ? p.count - 1 : K2RT41_IQ2S_NO_DEPENDENCY;
    std::copy(args.begin(), args.end(), c.args);
    ++p.count;
}

void project(k2rt41_iq2s_plan_v1 &p, bool gu) noexcept {
    constexpr uint32_t no_expert = UINT32_MAX;
    const uint32_t k = gu ? 2048 : 512, n = gu ? 1024 : 2048;

    const uint64_t w_bytes = k * n, p_bytes = w_bytes / 4, q_bytes = k * 32, result_bytes = n * 4;
    const uint32_t bank = gu ? K2RT41_IQ2S_GU_BANK : K2RT41_IQ2S_DOWN_BANK;
    const uint64_t raw_bytes = p.views[bank].bytes / experts;
    const uint32_t q = gu ? K2RT41_IQ2S_GU_Q : K2RT41_IQ2S_DOWN_Q;
    const uint32_t da = gu ? K2RT41_IQ2S_GU_DA : K2RT41_IQ2S_DOWN_DA;
    const uint32_t status = gu ? K2RT41_IQ2S_GU_STATUS : K2RT41_IQ2S_DOWN_STATUS;
    const uint32_t weights = gu ? K2RT41_IQ2S_GU_W : K2RT41_IQ2S_DOWN_W;
    const uint32_t partial = gu ? K2RT41_IQ2S_GU_P : K2RT41_IQ2S_DOWN_P;
    const uint32_t output = gu ? K2RT41_IQ2S_PAIRS : K2RT41_IQ2S_DOWN;
    append(p, K2RT41_IQ2S_ENCODE, no_expert,
           {view(gu ? K2RT41_IQ2S_X : K2RT41_IQ2S_H, r), view(q, w), view(da, w), view(status, w),
            scalar(k), scalar(gu ? 1 : top)});
    for (uint32_t i = 0; i < top; ++i) {
        const uint32_t expert = p.experts[i];
        const auto raw = view(bank, r, expert * raw_bytes, raw_bytes);
        append(p, K2RT41_IQ2S_DECODE, expert,
               {raw, view(K2RT41_IQ2S_ROM, r, 0, p.views[K2RT41_IQ2S_ROM].bytes), view(weights, w, i * w_bytes, w_bytes), scalar(k), scalar(n)});
        append(p, K2RT41_IQ2S_MAC, expert,
               {view(q, r, gu ? 0 : i * q_bytes, q_bytes), view(weights, r, i * w_bytes, w_bytes),
                view(partial, w, i * p_bytes, p_bytes), scalar(k), scalar(n)});
        append(p, K2RT41_IQ2S_FOLD, expert,
               {raw, view(partial, r, i * p_bytes, p_bytes), view(da, r, gu ? 0 : i * alignment, alignment),
                view(output, w, i * result_bytes, result_bytes), scalar(k), scalar(n)});
    }
    append(p, K2RT41_IQ2S_COMBINE, no_expert,
           {view(output, r), view(K2RT41_IQ2S_COEFF, r), view(gu ? K2RT41_IQ2S_H : K2RT41_IQ2S_Y, w), scalar(gu ? 0 : 1)});
}

bool ranges(const k2rt41_iq2s_plan_v1 &plan) noexcept {
    if (plan.count != K2RT41_IQ2S_COMMANDS) return false;
    for (uint32_t j = 0; j < plan.count; ++j) {
        const auto &c = plan.commands[j];
        for (uint32_t i = 0; i < c.argc; ++i) {
            const auto &a = c.args[i];
            if (a.kind != K2RT41_IQ2S_VIEW_ARG) continue;
            const auto &s = plan.views[a.role];
            if (!a.bytes || a.offset > s.bytes || a.bytes > s.bytes - a.offset ||
                a.bytes % block_bytes || a.offset % alignment || !(s.access & a.access)) return false;
        }
    }
    return true;
}
}  // namespace

extern "C" const k2rt41_iq2s_view_spec_v1 *k2rt41_iq2s_view_specs_v1(void) {
    return specs;
}

extern "C" const k2rt41_iq2s_kernel_v1 *k2rt41_iq2s_kernel_specs_v1(void) {
    return pin;
}

extern "C" const k2rt41_iq2s_kernel_v1 *k2rt41_iq2s_simd_specs_v1(void) {
    return simd_pin;
}

extern "C" const k2rt41_iq2s_kernel_v1 *k2rt41_iq2s_fast_specs_v1(void) {
    return fast_pin;
}

extern "C" const k2rt41_iq2s_view_spec_v1 *k2rt41_iq3xxs_view_specs_v1(void) {
    return xxs_specs.data();
}

extern "C" const k2rt41_iq2s_kernel_v1 *k2rt41_iq3xxs_kernel_specs_v1(void) {
    return xxs_pin;
}

extern "C" int32_t k2rt41_iq2s_prepare_v1(const k2rt41_iq2s_borrow_v1 *borrow, const k2rt41_request_v1 *request,
                                        k2rt41_iq2s_plan_v1 *output) {
    if (!borrow || !request || !output || borrow->size != sizeof(*borrow) || request->size != sizeof(*request) ||
        !borrow->owner || !borrow->generation || !borrow->stream || borrow->pd > 1 ||
        !hash(borrow->manifest_sha256) || !hash(request->manifest_sha256)) return K2RT41_INVALID;
    *output = {};
    const auto *expected = pin;
    const char *numeric = K2RT41_IQ2S_NUMERIC;
    const auto *layout = specs;
    if (equals(request->implementation, K2RT41_IQ3XXS_IMPLEMENTATION)) {
        layout = xxs_specs.data();
        expected = xxs_pin;
        numeric = K2RT41_IQ3XXS_NUMERIC;
    } else if (equals(request->implementation, K2RT41_IQ2S_FAST_IMPLEMENTATION)) {
        if (!(borrow->capabilities & K2RT41_IQ2S_CAP_HALFBOUND)) return K2RT41_UNSUPPORTED;
        expected = fast_pin;
        numeric = K2RT41_IQ2S_FAST_NUMERIC;
    } else if (equals(request->implementation, K2RT41_IQ2S_SIMD_IMPLEMENTATION)) {
        expected = simd_pin;
        numeric = K2RT41_IQ2S_SIMD_NUMERIC;
    } else if (!equals(request->implementation, K2RT41_IQ2S_IMPLEMENTATION)) {
        return K2RT41_UNSUPPORTED;
    }
    if (!equals(request->operation, K2RT41_IQ2S_OPERATION) ||
        !equals(request->numeric_contract, numeric) || !equals(request->manifest_sha256, borrow->manifest_sha256) ||
        (borrow->capabilities & K2RT41_IQ2S_CAP_ALL) != K2RT41_IQ2S_CAP_ALL ||
        !kernels(*borrow, expected)) return K2RT41_UNSUPPORTED;
    if (!request->params || request->params_bytes != top * sizeof(uint32_t) || !views(*borrow, *request, layout)) return K2RT41_INVALID;

    k2rt41_iq2s_plan_v1 plan{};
    plan.size = sizeof(plan);
    plan.pd = borrow->pd;
    if (borrow->capabilities & K2RT41_IQ2S_CAP_STATUS_READBACK) {
        plan.status_d2h_bytes = K2RT41_IQ2S_GU_STATUS_BYTES + K2RT41_IQ2S_DOWN_STATUS_BYTES;
    }
    plan.owner = borrow->owner;
    plan.generation = borrow->generation;
    plan.stream = borrow->stream;
    plan.manifest_sha256 = borrow->manifest_sha256;
    plan.views = request->views;
    plan.kernels = borrow->kernels;
    std::memcpy(plan.experts, request->params, sizeof(plan.experts));
    std::array<bool, experts> seen{};
    for (const auto expert : plan.experts) {
        if (expert >= experts || seen[expert]) return K2RT41_INVALID;
        seen[expert] = true;
    }
    project(plan, true);
    project(plan, false);
    if (!ranges(plan)) return K2RT41_INVALID;
    *output = plan;
    return K2RT41_OK;
}

extern "C" int32_t k2rt41_iq2s_top8_v1(void *session, const k2rt41_request_v1 *request, k2rt41_stats_v1 *stats) {
    if (!stats || stats->size != sizeof(*stats)) return K2RT41_INVALID;
    *stats = {};
    stats->size = sizeof(*stats);
    const auto *borrow = static_cast<const k2rt41_iq2s_borrow_v1 *>(session);
    k2rt41_iq2s_plan_v1 plan{};
    const auto prepared = k2rt41_iq2s_prepare_v1(borrow, request, &plan);
    if (prepared != K2RT41_OK) return prepared;
    if (!borrow->preflight || !borrow->submit || !borrow->complete || !borrow->owner_context) return K2RT41_UNSUPPORTED;
    const auto preflight = borrow->preflight(borrow->owner_context, &plan);
    if (preflight != K2RT41_OK) {
        if (preflight == K2RT41_INVALID || preflight == K2RT41_UNSUPPORTED) return preflight;
        return K2RT41_FAILED;
    }

    uint64_t ticket = 0;
    const auto submitted = borrow->submit(borrow->owner_context, &plan, &ticket);
    const auto submit_status = submitted == K2RT41_OK && ticket ? K2RT41_OK : K2RT41_FAILED;
    k2rt41_iq2s_completion_v1 completion{};
    completion.size = sizeof(completion);
    completion.stats.size = sizeof(completion.stats);
    const auto done = borrow->complete(borrow->owner_context, ticket, submit_status, &completion);
    if (completion.stats.size == sizeof(completion.stats)) *stats = completion.stats;
    const auto expected_gu = plan.status_d2h_bytes ? K2RT41_IQ2S_GU_STATUS_BYTES : 0;
    const auto expected_down = plan.status_d2h_bytes ? K2RT41_IQ2S_DOWN_STATUS_BYTES : 0;
    if (submit_status != K2RT41_OK || done != K2RT41_OK || completion.size != sizeof(completion) ||
        completion.stats.size != sizeof(completion.stats) || completion.flags != K2RT41_IQ2S_COMPLETE_ALL ||
        completion.gu_status_mask != 1 || completion.down_status_mask != (1u << top) - 1 ||
        completion.gu_status_d2h_bytes != static_cast<uint32_t>(expected_gu) ||
        completion.down_status_d2h_bytes != static_cast<uint32_t>(expected_down) ||
        completion.write_id != plan.views[K2RT41_IQ2S_Y].write_id || stats->launches != K2RT41_IQ2S_COMMANDS ||
        stats->waits != 1 || stats->reserved || stats->h2d_bytes || stats->d2h_bytes != plan.status_d2h_bytes || stats->d2d_bytes ||
        stats->peer_bytes) return K2RT41_FAILED;
    return K2RT41_OK;
}
