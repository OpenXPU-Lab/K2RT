// SPDX-License-Identifier: Apache-2.0
// Access requires the Dense controlled() scope and its Common mutex.
k2rt_dense_q4 *flash59_contexts = nullptr;

bool flash59_registered(const k2rt_dense_q4 *ctx) {
    for (auto *it = flash59_contexts; it; it = it->flash59_next) {
        if (it == ctx) return true;
    }
    return false;
}

void flash59_attach(k2rt_dense_q4 *ctx) {
    static uint64_t last = 0;
    if (last == UINT64_MAX) return;
    ctx->flash59_generation = ++last;
    ctx->flash59_next = flash59_contexts;
    flash59_contexts = ctx;
}

void flash59_detach(k2rt_dense_q4 *ctx) {
    auto **link = &flash59_contexts;
    while (*link && *link != ctx) link = &(*link)->flash59_next;
    if (*link) *link = ctx->flash59_next;
    ctx->flash59_next = nullptr;
    ctx->flash59_generation = 0;
}
