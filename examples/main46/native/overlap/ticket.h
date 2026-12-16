#pragma once
// SPDX-License-Identifier: Apache-2.0
#ifdef __cplusplus
#include <chrono>
#include <memory>
#include <utility>
#include <array>
#ifndef K2RT52_OVERLAP
#define K2RT52_OVERLAP 0
#endif
#ifndef K2RT52_TRACE
#define K2RT52_TRACE 0
#endif
namespace moe52 {
using Time = uint64_t;
inline Time now() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Prepared;
struct Dispose { void operator()(Prepared*) const noexcept; };
struct Ticket {
    std::unique_ptr<Prepared,Dispose> plan;
    unsigned rows{}, groups{}, counts[3]{};
    size_t first{};
    Time begin{},end{};
};
struct Window {
    using Span=std::pair<Time,Time>;
    std::array<Span,272> calls{};
    unsigned used{};
    Time issued{},submitted{},completed{};
    void* worker{};
    void (*kick)(void*) noexcept = nullptr;
};
#pragma GCC visibility push(hidden)
void compile(Ticket&,const uint64_t*,const Moe45View*,const Moe45View*,const uint32_t*,const Moe45View*);
int run(k2rt_v04_session*,uint32_t,uint32_t,const Ticket&,const float*,const float*,float*,Moe45Result*,Window*) noexcept;
size_t bytes() noexcept;
#pragma GCC visibility pop
}
#endif
