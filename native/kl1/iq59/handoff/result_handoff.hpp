// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <type_traits>

namespace k2rt::iq59host {

// The caller owns the result objects and serializes access. This is only for
// rebuilds. Never call it on an ordinary cache hit. The fence is the existing
// scheduler's completion fence, including queued copies to parent outputs.
template<class Result,class Fence>
void before_rebuild(Result*& active, Result* next, Fence fence) {
    static_assert(std::is_void_v<std::invoke_result_t<Fence&>>,
                  "a fallible fence needs an owner adapter that stops on failure");
    Result* old=active;
    active=nullptr;
    const bool owned=old && old->holds_experts59();
    if(owned || next->holds_experts59()) fence();
    if(owned && old!=next) old->reset();
    next->reset();
}

// Failed graph construction, allocation or submission can retain borrowed
// state, even before the first command. Do not treat failure as a miss, run
// fallback, commit output, or undo the parent memory module's recovery.
template<class Result,class Fence,class Forget>
void discard_failed(Result*& active, Result* result, Fence fence, Forget forget) {
    static_assert(std::is_void_v<std::invoke_result_t<Fence&>> &&
                  std::is_void_v<std::invoke_result_t<Forget&>>,
                  "the owner must check drain and reset status, never discard it");
    if(!result->holds_experts59())return;
    active=nullptr;
    fence();
    forget();
    result->reset();
}
} // namespace k2rt::iq59host
