// SPDX-License-Identifier: Apache-2.0
#ifndef K2RT41_V04_SUBMIT19_H
#define K2RT41_V04_SUBMIT19_H

#include "k2rt41_iq2s.h"
#include "provider.h"
#include "dispatch42_mode.h"

#include <array>

namespace k2rt41::submit19 {

static_assert(K2RT_V04_ARGS == 17, "submit19 requires the pinned native17 provider header");

struct Span {
    uint64_t id, offset;  // Existing v04 allocation and allocation-relative view start.
};

struct Reservation {
    uint64_t ticket, write_id;
};

enum class Disposition { publishable, invalidate, quarantine };

struct Evidence {
    k2rt_v04_report before{}, after_wait{}, after_status{}, after_drain{}, after{};
    bool before_valid{}, after_wait_valid{}, after_status_valid{}, after_drain_valid{}, after_valid{};
    bool drain_attempted{}, retired{}, expired{};
    int32_t launch_status{}, wait_status{}, drain_status{}, download_status{}, finish_status{};
    uint32_t failed_command{UINT32_MAX};
    uint32_t gu_status_mask{}, down_status_mask{}, gu_status_bytes{}, down_status_bytes{};
};

struct Owner {
    void *context;
    // Pure same-owner checks of manifest, pins, bank slots, input provenance,
    // alias/physical range, coefficient order, and bounded arithmetic.
    int32_t (*verify)(void *, const k2rt41_iq2s_plan_v1 *);
    int32_t (*resolve)(void *, const k2rt41_view_v1 *, Span *);
    // Atomically recheck the supplied plan and affine spans against the live
    // owner, locking all writes and their provenance for this one batch.
    // On failure either roll back or return a reservation for finish to retire.
    int32_t (*reserve)(void *, const k2rt41_iq2s_plan_v1 *, const Span *, Reservation *);
    // publishable retains a valid write ID for the caller to publish after OK.
    // Any failure here must leave writes invalid or quarantined atomically.
    int32_t (*finish)(void *, const Reservation *, Disposition, const Evidence *);
    // Nonzero monotonic nanoseconds from the same clock as deadline_ns.
    uint64_t (*now_ns)(void *);
};

struct Config {
    k2rt_v04_session *session;
    uint32_t pd;
    uint64_t owner, generation, stream, deadline_ns;
    const char *manifest_sha256;
    // Five already bound v04 IDs in exact native17 role order. Identity,
    // owner and executable mapping must be independently verified by Owner.
    const k2rt41_iq2s_kernel_v1 *kernels;
    Owner hooks;
    // Both zero for affine GU. Otherwise, the trusted owner verifies and
    // reserves BOTH physical halves via hooks.context. resolve() is skipped
    // for GU_BANK. reserve() gets the start of the low half in that slot.
    std::array<main41::View, 2> gu_banks{};
};

// One trusted, opening-thread, exclusive v04 session borrower. Use borrow()
// through native17's operator so it checks the plan types, pins and geometry.
// Owner callbacks are nonthrowing and may only inspect/change host owner state.
// Until report deltas close, keep this session free of unrelated work.
class Adapter final {
public:
    explicit Adapter(Config config) noexcept : config_(config) {}
    Adapter(const Adapter &) = delete;
    Adapter &operator=(const Adapter &) = delete;

    k2rt41_iq2s_borrow_v1 borrow() noexcept;
    const Evidence &evidence() const noexcept { return evidence_; }
    bool quarantined() const noexcept { return quarantined_; }

private:
    struct Command {
        uint64_t id;
        uint32_t count;
        std::array<k2rt_v04_arg, K2RT41_IQ2S_MAX_ARGS> args;
    };

    static int32_t preflight_callback(void *, const k2rt41_iq2s_plan_v1 *);
    static int32_t submit_callback(void *, const k2rt41_iq2s_plan_v1 *, uint64_t *);
    static int32_t complete_callback(void *, uint64_t, int32_t, k2rt41_iq2s_completion_v1 *);

    bool expired() noexcept;
    int32_t prepare(const k2rt41_iq2s_plan_v1 *);
    int32_t submit(const k2rt41_iq2s_plan_v1 *, uint64_t *);
    int32_t complete(uint64_t, int32_t, k2rt41_iq2s_completion_v1 *);
    bool report(k2rt_v04_report &, bool &) const noexcept;
    bool read_status();
    bool retire();
    void drain();

    Config config_;
    Evidence evidence_{};
    std::array<Span, K2RT41_IQ2S_VIEWS> spans_{};
    std::array<Command, K2RT41_IQ2S_COMMANDS> commands_{};
    Reservation reservation_{};
    uint64_t last_time_ = 0, y_write_id_ = 0;
    bool active_ = false, submitted_ = false, quarantined_ = false;
};

}  // namespace k2rt41::submit19

#endif
