// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "provider.h"
#include <cstddef>
#include <cstdint>

namespace k2rt::kl1 {
// An explicit chain of primary-stream kernels on one domain. No implicit
// fence removal from arbitrary graphs. The caller declares that there is
// no host observation between these kernels. All storage remains borrowed
// until the final wait, including on owner-led failure recovery.
template<std::size_t Max>
class OrderedChain final {
    static_assert(Max > 0);
    k2rt_v04_graph_command commands_[Max + 1]{};
    std::size_t count_ = 0;
    bool invalid_ = false;
public:
    [[nodiscard]] bool append(const k2rt_v04_graph_command &op) noexcept {
        if (invalid_ || count_ >= Max || op.kind != K2RT_V04_GRAPH_LAUNCH ||
            op.pd >= K2RT_V04_PDS || (count_ && commands_[0].pd != op.pd) ||
            !op.id || !op.arg_count || op.arg_count > K2RT_V04_ARGS ||
            op.dst_pd || op.offset || op.dst_id || op.dst_offset || op.bytes) {
            invalid_ = true;
            return false;
        }
        commands_[count_++] = op;
        commands_[count_] = {};
        commands_[count_].pd = op.pd;
        commands_[count_].kind = K2RT_V04_GRAPH_WAIT;
        return true;
    }
    [[nodiscard]] std::size_t size() const noexcept {
        return (!count_ || invalid_) ? 0 : count_ + 1;
    }
    [[nodiscard]] const k2rt_v04_graph_command *data() const noexcept {
        return size() ? commands_ : nullptr;
    }
};
} // namespace k2rt::kl1
