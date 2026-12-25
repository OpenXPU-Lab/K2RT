// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "provider.h"
#include <cstddef>
#include <cstdint>

namespace k2rt::kl1 {
// Borrows a single owner-thread session. A batch holds no activation or
// weight data. The owner retains every referenced allocation through wait.
// Command accepts caller-owned args.data(), count and kernel fields.
class StreamBatch final {
    k2rt_v04_session *session_;
    unsigned pending_ = 0;
    int first_ = 0;
    int remember(int rc) noexcept {
        if (!first_) first_ = rc;
        return first_;
    }
public:
    explicit StreamBatch(k2rt_v04_session *s) noexcept : session_(s) {}
    StreamBatch(const StreamBatch&) = delete;
    StreamBatch& operator=(const StreamBatch&) = delete;
    ~StreamBatch() { if (pending_) (void)complete(); }
    unsigned pending() const noexcept { return pending_; }
    // Use only after all participating domains passed validate_launch for
    // these exact handles and views in the current owner generation.
    int enqueue_checked(unsigned pd, std::uint64_t kernel,
                        const k2rt_v04_arg *args, std::size_t count) noexcept {
        if (first_) return first_;
        if (!session_ || pd>1 || !kernel || !args || !count || count>17)
            return remember(-1);
        pending_ |= 1u<<pd; // a failed launch can still require a drain
        return remember(k2rt_v04_launch(session_,pd,kernel,args,count));
    }
    template<class Command>
    int enqueue(unsigned pd, const Command *cmd, std::size_t n) noexcept {
        if (first_) return first_;
        if (!session_ || pd>1 || !cmd || !n) return remember(-1);
        for (std::size_t i=0; i<n; ++i) {
            const auto &c=cmd[i];
            if (!c.count || c.count>c.args.size() || c.count>17 || !c.kernel)
                return remember(-1);
            const int rc=k2rt_v04_validate_launch(session_,pd,c.kernel,c.args.data(),c.count);
            if (rc) return remember(rc);
        }
        for (std::size_t i=0; i<n; ++i) {
            const auto &c=cmd[i];
            if (enqueue_checked(pd,c.kernel,c.args.data(),c.count)) break;
        }
        return first_;
    }
    // One tail wait per affected physical domain. Preserve the first error
    // even if another domain also fails. A failed batch cannot be reused.
    [[nodiscard]] int complete() noexcept {
        for (unsigned pd=0; pd<2; ++pd)
            if (pending_ & (1u<<pd)) {
                pending_ &= ~(1u<<pd);
                remember(k2rt_v04_wait(session_,pd));
            }
        return first_;
    }
};
} // namespace k2rt::kl1
