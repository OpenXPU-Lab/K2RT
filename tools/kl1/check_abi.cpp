// SPDX-License-Identifier: Apache-2.0
#include "k2rt_core.h"
#include "k2rt_stack.h"
#include <cstdio>

int main() {
    k2rt_core_api_v1 core{};
    uint32_t n = 0;
    k2rt_request req{1, 0, 0, 0, sizeof(core)};
    constexpr uint64_t required = K2RT_CORE_BUFFER | K2RT_CORE_POOL |
                                  K2RT_CORE_DISPATCH | K2RT_CORE_QUEUE;
    if (k2rt_core_get_api(&req, &core, &n) || n != sizeof(core) ||
        core.major != 1 || core.bytes != n || !core.query ||
        (core.capabilities & required) != required) return 1;
    k2rt_stack_api_v1_3 stack{};
    req = {1, 3, 3, 0, sizeof(stack)};
    if (k2rt_stack_get_api(&req, &stack, &n) || n != sizeof(stack)) return 2;
    auto &api = stack.base.base.base;
    if (api.major != 1 || api.minor != 3 || api.bytes != n || !api.plan ||
        !api.open || !api.run || !stack.run_io) return 3;
    std::puts("Core 1.0 and Stack 1.3 loaded. No device opened.");
    return 0;
}
