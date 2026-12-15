// SPDX-License-Identifier: Apache-2.0
#include "adapter.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace k2rt41::submit19;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, #expr); std::abort(); } } while (false)

enum class Fault { none, unpinned, bad_plan, unsupported_owner, alias, reserve, reserve_partial, wrong_write,
                   launch, timeout, wait, undrained, report, final_report, gu_zero, down_padding, download,
                   unexpected_transfer, finish };

struct k2rt_v04_session {
    bool xxs = false;
    std::array<main41::View, 2> banks{};
    k2rt_v04_report state{};
    Fault fault{};
    uint64_t now = 1;
    uint32_t validates{}, launches{}, waits{}, reads{}, reports{}, verifies{}, resolves{}, reserves{}, finishes{};
    Disposition disposition{};
};

namespace {
constexpr uint32_t pd = 0;
constexpr uint64_t owner = 11, generation = 12, stream = 13, deadline = 1000;
constexpr uint64_t ticket = 27, allocation = 400, physical = 1000, write_id = 200, offset = 256, binding = 90;
constexpr char manifest[] = "0123456789012345678901234567890123456789012345678901234567890123";
constexpr uint32_t route[] = {128, 255, 127, 0, 34, 161, 100, 212};
constexpr size_t argc[] = {6, 5, 5, 6, 4};
constexpr size_t pointers[] = {4, 3, 3, 4, 3};

void inspect(bool xxs, uint32_t actual_pd, uint64_t id, const k2rt_v04_arg *args, size_t count) {
    CHECK(actual_pd == pd && id >= binding && id < binding + std::size(argc));
    const auto kernel = id - binding;
    CHECK(count == argc[kernel]);
    for (size_t i = 0; i < count; ++i) {
        CHECK(!args[i].reserved);
        if (i < pointers[kernel]) {
            if (args[i].value == 2000 || args[i].value == 2001) {
                CHECK(args[i].kind == K2RT_V04_PTR && !i);
                continue;
            }
            CHECK(args[i].kind == K2RT_V04_PTR && args[i].value >= physical && args[i].offset >= offset && args[i].bytes);
            const auto role = args[i].value - physical;
            CHECK(role < K2RT41_IQ2S_VIEWS);
            const auto size = (xxs ? k2rt41_iq3xxs_view_specs_v1() : k2rt41_iq2s_view_specs_v1())[role].bytes;
            CHECK(args[i].offset - offset <= size && args[i].bytes <= size - (args[i].offset - offset));
        } else {
            CHECK(args[i].kind == K2RT_V04_U32 && !args[i].offset && !args[i].bytes);
        }
    }
}

k2rt_v04_session &mock(void *context) { return *static_cast<k2rt_v04_session *>(context); }

int32_t verify(void *context, const k2rt41_iq2s_plan_v1 *plan) {
    auto &s = mock(context);
    ++s.verifies;
    CHECK(plan->owner == owner && plan->generation == generation && plan->stream == stream && plan->pd == pd);
    CHECK(plan->status_d2h_bytes == 576 && std::equal(std::begin(route), std::end(route), plan->experts));
    return s.fault == Fault::unsupported_owner ? K2RT41_UNSUPPORTED : K2RT41_OK;
}

int32_t resolve(void *context, const k2rt41_view_v1 *view, Span *span) {
    auto &s = mock(context);
    ++s.resolves;
    const auto role = view->allocation - allocation;
    CHECK(view->pd == pd && view->owner == owner && role < K2RT41_IQ2S_VIEWS);
    *span = {s.fault == Fault::alias ? physical : physical + role, view->offset};
    return K2RT41_OK;
}

int32_t reserve_writes(void *context, const k2rt41_iq2s_plan_v1 *plan, const Span *spans, Reservation *result) {
    auto &s = mock(context);
    CHECK(s.verifies == 2 && s.validates == 104 && !s.launches);
    CHECK(spans[K2RT41_IQ2S_Y].id == physical + K2RT41_IQ2S_Y);
    ++s.reserves;
    if (s.fault == Fault::reserve) return K2RT41_FAILED;
    *result = {ticket, plan->views[K2RT41_IQ2S_Y].write_id - (s.fault == Fault::wrong_write)};
    return s.fault == Fault::reserve_partial ? K2RT41_FAILED : K2RT41_OK;
}

int32_t finish(void *context, const Reservation *reserved, Disposition disposition, const Evidence *evidence) {
    auto &s = mock(context);
    CHECK(s.reserves == 1 && reserved->ticket == ticket && evidence->before_valid);
    s.disposition = disposition;
    ++s.finishes;
    return s.fault == Fault::finish ? K2RT41_FAILED : K2RT41_OK;
}

uint64_t now(void *context) { return mock(context).now; }

struct Fixture {
    k2rt_v04_session session;
    std::array<k2rt41_iq2s_kernel_v1, K2RT41_IQ2S_KERNELS> kernels{};
    std::array<k2rt41_view_v1, K2RT41_IQ2S_VIEWS> views{};
    k2rt41_request_v1 request{};
    Adapter adapter;

    explicit Fixture(Fault fault, bool xxs = false, std::array<main41::View, 2> banks = {})
        : adapter(Config{&session, pd, owner, generation, stream, deadline, manifest, kernels.data(),
                         Owner{&session, verify, resolve, reserve_writes, finish, now}, banks}) {
        session.banks = banks;
        session.xxs = xxs;
        session.fault = fault;
        session.state.pd_mask = 1u << pd;
        session.state.pinned_mask = fault == Fault::unpinned ? 0 : 1u << pd;
        // Nonzero baseline records must not be mistaken for this transaction.
        session.state.launches = session.state.launch_attempts = 17;
        session.state.waits = 5;
        session.state.d2h_bytes = 1234;
        const auto *specs = xxs ? k2rt41_iq3xxs_view_specs_v1() : k2rt41_iq2s_view_specs_v1();
        for (size_t i = 0; i < views.size(); ++i) {
            const auto &spec = specs[i];
            views[i] = {sizeof(k2rt41_view_v1), pd, K2RT41_HBM, spec.access, owner, generation,
                        allocation + i, write_id + i, offset, spec.bytes, spec.name, spec.dtype,
                        spec.layout, spec.rank, 256, spec.dims, spec.strides};
        }
        std::copy_n(xxs ? k2rt41_iq3xxs_kernel_specs_v1() : k2rt41_iq2s_kernel_specs_v1(), kernels.size(), kernels.begin());
        for (size_t i = 0; i < kernels.size(); ++i) kernels[i].binding = binding + i;
        request = {sizeof(request), static_cast<uint32_t>(views.size()), K2RT41_IQ2S_OPERATION,
                   xxs ? K2RT41_IQ3XXS_IMPLEMENTATION : K2RT41_IQ2S_IMPLEMENTATION,
                   xxs ? K2RT41_IQ3XXS_NUMERIC : K2RT41_IQ2S_NUMERIC, manifest, views.data(), route, sizeof(route)};
    }

    int32_t run(k2rt41_stats_v1 &stats) {
        auto borrow = adapter.borrow();
        stats = {};
        stats.size = sizeof(stats);
        return k2rt41_iq2s_top8_v1(&borrow, &request, &stats);
    }
};
}  // namespace

extern "C" k2rt_status k2rt_v04_validate_launch(k2rt_v04_session *s, uint32_t p, uint64_t id,
                                                 const k2rt_v04_arg *args, size_t count) {
    inspect(s->xxs, p, id, args, count);
    ++s->validates;
    return s->fault == Fault::bad_plan && s->validates == 52 ? K2RT_UNSUPPORTED : K2RT_OK;
}

extern "C" k2rt_status k2rt_v04_launch(k2rt_v04_session *s, uint32_t p, uint64_t id,
                                        const k2rt_v04_arg *args, size_t count) {
    inspect(s->xxs, p, id, args, count);
    CHECK(s->validates == 104 && s->reserves == 1 && !s->waits && !s->reads);
    const auto index = s->launches++;
    CHECK(index < 52);
    const auto phase = index % 26;
    const auto role = phase == 0 ? uint32_t{K2RT41_IQ2S_ENCODE} : phase == 25 ? uint32_t{K2RT41_IQ2S_COMBINE} :
                      uint32_t{K2RT41_IQ2S_DECODE} + (phase - 1) % 3;
    CHECK(id == binding + role);
    if (s->banks[0].id && (role == K2RT41_IQ2S_DECODE || role == K2RT41_IQ2S_FOLD)) {
        const uint32_t expert = route[(phase-1)/3];
        if (index < 26) {
            const auto &part = s->banks[expert >= 128];
            CHECK(args[0].value == part.id && args[0].bytes == part.bytes/128);
            CHECK(args[0].offset == part.offset + (expert & 127) * (part.bytes/128));
        } else {
            CHECK(args[0].value == physical + K2RT41_IQ2S_DOWN_BANK);
            CHECK(args[0].offset == offset + expert * args[0].bytes);
        }
    }
    ++s->state.launch_attempts;
    s->state.pending_mask = 1u << pd;
    if (s->fault == Fault::launch && index == 15) {
        s->state.failed = 1;
        s->state.ambiguous_mask = 1u << pd;
        return K2RT_BACKEND;
    }
    ++s->state.launches;
    s->state.launch_ns += 7;
    if (s->fault == Fault::timeout && index == 20) s->now = deadline;
    return K2RT_OK;
}

extern "C" k2rt_status k2rt_v04_wait(k2rt_v04_session *s, uint32_t p) {
    CHECK(p == pd);
    ++s->waits;
    if ((s->fault == Fault::wait && s->waits == 1) || s->fault == Fault::undrained) return K2RT_BACKEND;
    if (s->state.pending_mask) ++s->state.waits;
    s->state.wait_ns += 19;
    s->state.pending_mask = s->state.ambiguous_mask = 0;
    return K2RT_OK;
}

extern "C" k2rt_status k2rt_v04_report_state(k2rt_v04_session *s, k2rt_v04_report *report) {
    ++s->reports;
    if ((s->fault == Fault::report && s->waits == 1) ||
        (s->fault == Fault::final_report && s->waits == 1 && s->reads == 2)) return K2RT_OWNER;
    *report = s->state;
    return K2RT_OK;
}

extern "C" k2rt_status k2rt_v04_download(k2rt_v04_session *s, uint32_t p, uint64_t id, uint64_t start,
                                          void *dest, uint64_t bytes) {
    CHECK(p == pd && start == offset && s->launches == 52 && s->waits == 1 && !s->state.pending_mask);
    const bool down = ++s->reads == 2;
    CHECK(s->reads <= 2 && id == physical + (down ? K2RT41_IQ2S_DOWN_STATUS : K2RT41_IQ2S_GU_STATUS));
    CHECK(bytes == (down ? 512u : 64u));
    if (down && s->fault == Fault::download) {
        s->state.failed = 1;
        s->state.pending_mask = 1u << pd;
        return K2RT_BACKEND;
    }
    auto *out = static_cast<uint8_t *>(dest);
    std::memset(out, 0, bytes);
    for (uint64_t i = 0; i < bytes; i += 64) out[i] = 1;
    if (!down && s->fault == Fault::gu_zero) out[0] = 0;
    if (down && s->fault == Fault::down_padding) out[4 * 64 + 63] = 1;
    s->state.d2h_bytes += bytes;
    if (s->fault == Fault::unexpected_transfer) ++s->state.h2d_bytes;
    return K2RT_OK;
}

int main() {
    k2rt41_stats_v1 stats{};
    using Banks = std::array<main41::View, 2>;
    for (bool is_xxs : {false, true}) {
        const uint64_t half = is_xxs ? 102760448 : 85983232;
        for (Banks banks : {Banks{{{2000,403947520,half},{2001,0,half}}},
                            Banks{{{2000,256,half},{2000,half+1024,half}}}}) {
            Fixture pair(Fault::none, is_xxs, banks);
            CHECK(pair.run(stats)==K2RT41_OK && stats.launches==52 && stats.waits==1);
            CHECK(pair.session.resolves==2*(K2RT41_IQ2S_VIEWS-1));
        }
        for (main41::View bad : {main41::View{}, main41::View{2000,half,half},
                 main41::View{2001,0,half-256}, main41::View{2001,1,half},
                 main41::View{2001,UINT64_MAX-255,half}, main41::View{physical,256,half},
                 main41::View{physical+K2RT41_IQ2S_Y,0,half}}) {
            Fixture invalid(Fault::none,is_xxs,Banks{{{2000,256,half},bad}});
            CHECK(invalid.run(stats)==K2RT41_INVALID && !invalid.session.launches && !invalid.session.reserves);
        }
    }
    Fixture xxs(Fault::none, true);
    CHECK(xxs.run(stats) == K2RT41_OK && stats.launches == 52 && stats.waits == 1 && stats.d2h_bytes == 576);
    Fixture good(Fault::none);
    CHECK(good.run(stats) == K2RT41_OK);
    CHECK(stats.launches == 52 && stats.waits == 1 && stats.d2h_bytes == 576 && stats.submit_ns == 364 && stats.wait_ns == 19);
    CHECK(!stats.h2d_bytes && !stats.d2d_bytes && !stats.peer_bytes && !good.adapter.quarantined());
    CHECK(good.session.reads == 2 && good.session.finishes == 1 && good.session.disposition == Disposition::publishable);
    CHECK(good.adapter.evidence().gu_status_mask == 1 && good.adapter.evidence().down_status_mask == 255);

    for (Fault fault : {Fault::unpinned, Fault::bad_plan, Fault::unsupported_owner, Fault::alias, Fault::reserve}) {
        Fixture f(fault);
        CHECK(f.run(stats) != K2RT41_OK && !f.session.launches && !f.session.reads && !f.session.finishes && !f.session.waits);
    }
    for (Fault fault : {Fault::reserve_partial, Fault::wrong_write, Fault::launch, Fault::timeout,
                        Fault::wait, Fault::undrained, Fault::report, Fault::final_report, Fault::download,
                        Fault::unexpected_transfer}) {
        Fixture f(fault);
        CHECK(f.run(stats) == K2RT41_FAILED && f.session.finishes == 1 && f.session.disposition == Disposition::quarantine);
        CHECK(f.adapter.quarantined() && f.session.waits >= 1);
        const auto &e = f.adapter.evidence();
        if (fault == Fault::launch) CHECK(e.failed_command == 15 && e.retired && f.session.launches == 16);
        if (fault == Fault::timeout) CHECK(e.failed_command == 21 && e.retired && e.expired && !f.session.reads);
        if (fault == Fault::wait || fault == Fault::report) CHECK(e.retired && f.session.waits == 2 && !f.session.reads);
        if (fault == Fault::final_report) CHECK(e.retired && e.drain_attempted && !e.after_status_valid &&
                                                e.after_drain_valid && f.session.waits == 2 && f.session.reads == 2);
        if (fault == Fault::undrained) CHECK(!e.retired && f.session.waits == 2 && !f.session.reads);
        if (fault == Fault::download) CHECK(e.retired && f.session.waits == 2 && e.gu_status_bytes == 64 && !e.down_status_bytes);
        const auto total = f.session.launches;
        CHECK(f.run(stats) == K2RT41_FAILED && f.session.launches == total);
    }
    for (Fault fault : {Fault::gu_zero, Fault::down_padding}) {
        Fixture f(fault);
        CHECK(f.run(stats) == K2RT41_FAILED && f.session.finishes == 1 && f.session.disposition == Disposition::invalidate);
        CHECK(!f.adapter.quarantined() && stats.d2h_bytes == 576);
        if (fault == Fault::down_padding) CHECK(f.adapter.evidence().down_status_mask == 239);
    }
    Fixture failure(Fault::finish);
    CHECK(failure.run(stats) == K2RT41_FAILED && failure.adapter.quarantined() && failure.session.finishes == 1);

    std::puts("v04 submit19 mock PASS: exact 52/1, status-only D2H 576, preflight and failure recovery");
}
