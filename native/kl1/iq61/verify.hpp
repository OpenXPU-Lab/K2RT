// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

namespace k2rt::iq61 {
using U = std::uint64_t;

inline void require(bool ok) {
    if (!ok) throw std::runtime_error("IQ61 owner verification failed");
}

// Immutable compiler words and authenticated live owner data are separate.
// No runtime handles or permissions come from the compiler.
struct Reference {
    const U *words;
    std::size_t count;
    unsigned launches;
    bool scalar;
};
struct Live {
    const void *parent;
    const void *session;
    U generation, allocation, origin, capacity, sequence;
    unsigned layer, rows, experts, gu, down;
    std::array<U,8> handles; // role ordinal -> installed ID; zero only for unused roles
    std::thread::id thread;
};

template<class Spec, class Chain>
class Verify final {
    using Hook = void (*)(const Spec&, const Chain&, bool);
    const Reference ref;
    const Live live;
    const Hook original;
    bool visited = false;
    inline static thread_local Verify *active = nullptr;

    static void verify(const Spec& s, const Chain& chain, bool scalar) {
        require(active && !active->visited);
        auto& g = *active;
        const auto& r = g.ref;
        const auto& b = g.live;
        require(scalar == r.scalar && chain.size() == std::size_t(r.launches)+1 &&
                s.lease.session == b.session && !s.lease.pd &&
                s.lease.generation == b.generation && s.lease.reservation == b.allocation &&
                s.layer == b.layer && s.experts == b.experts && s.gu == b.gu && s.down == b.down);
        // Spec.lease.sequence is the registration seed. Check the current ticket in run().
        for (unsigned i=0; i<8; ++i) require(s.code[i].id == b.handles[i]);
        for (const auto& v : s.mem) {
            require(v.id == b.allocation && v.capacity == b.capacity && v.bytes &&
                    v.at >= b.origin && !(v.at%256) && v.at <= b.capacity &&
                    v.bytes <= b.capacity-v.at);
        }
        auto ops = chain.data();
        using Op = std::remove_cv_t<std::remove_reference_t<decltype(ops[0])>>;
        static_assert(sizeof(Op)==600 && offsetof(Op,args)==56 &&
                      sizeof(ops[0].args[0])==32 && std::extent_v<decltype(ops[0].args)> == 17,
                      "expected v04 17-argument ABI");
        require(ops != nullptr);
        std::size_t pos = 0;
        auto take = [&]() -> U { require(pos < r.count); return r.words[pos++]; };
        for (unsigned i=0; i<=r.launches; ++i) {
            const auto& c = ops[i];
            require(!c.pd && !c.dst_pd && !c.offset && !c.dst_id && !c.dst_offset && !c.bytes);
            if (i == r.launches) {
                require(c.kind == 4 && !c.id && !c.arg_count);
            } else {
                const U role = take();
                require(role < 8 && c.kind == 1 && c.id && c.id == b.handles[role] &&
                        c.arg_count == take());
                const unsigned ptrs = role==0 || role==5 || role==7 ? 4 : 3;
                require(c.arg_count == ptrs+(role==3 ? 1u : 2u));
                for (unsigned j=0; j<c.arg_count; ++j) {
                    const auto& a = c.args[j];
                    require(!a.reserved && a.kind == take() && a.kind == (j<ptrs ? 1u : 2u));
                    if (j<ptrs) {
                        require(a.value == b.allocation && a.offset >= b.origin &&
                                !(a.offset%256) && a.offset <= b.capacity && a.bytes &&
                                a.bytes <= b.capacity-a.offset && a.offset-b.origin == take());
                    } else {
                        require(!a.offset && !a.bytes && a.value <= UINT32_MAX && a.value == take());
                    }
                    require(a.bytes == take());
                }
            }
            for (unsigned j=c.arg_count; j<17; ++j) {
                const auto& a=c.args[j];
                require(!a.kind && !a.reserved && !a.bytes && !a.offset && !a.value);
            }
        }
        require(pos == r.count);
        g.original(s,chain,scalar);  // mandatory original SHA and stream check
        g.visited = true;
    }

    Verify(Reference r, Live b, Hook h):ref(r),live(b),original(h) {}
public:
    // Only from the already serialized owner thread. Parent verifies and spends
    // the independently authenticated one-shot approval in claim before setup.
    template<class Parent, class Borrow, class Pool, class Claim>
    static int run(Parent& p, Borrow& a, const Pool& pool, Live b, Reference r,
                   const std::int32_t *ids, const float *c, const float *x, float *y,
                   Claim claim) try {
        require(!active && a.core && a.core->verify_plan == &Borrow::stream &&
                p.ready && b.parent == &p && b.thread == std::this_thread::get_id() &&
                p.s && b.session == p.s && a.lease.session == p.s && !a.lease.pd &&
                b.generation && b.generation == p.generation && b.generation == a.lease.generation &&
                b.sequence && b.sequence != UINT64_MAX && b.sequence == a.lease.sequence &&
                b.allocation && b.allocation == a.lease.reservation && b.allocation == pool.id &&
                !pool.pd && pool.size == b.capacity && b.origin == a.base &&
                !(b.origin%256) && b.origin < b.capacity && b.rows>=4 && b.rows<=32 &&
                ids && c && x && y && r.words && r.launches && r.launches < 2048 &&
                r.count >= 14u*r.launches && r.count <= 20u*r.launches);
        for (unsigned i=0; i<8; ++i) {
            const unsigned type=i<6 ? 22u : 18u;
            const bool used=i<4 || b.gu==type || b.down==type;
            require(bool(b.handles[i])==used);
            for (unsigned j=0; j<i && used; ++j) require(b.handles[i]!=b.handles[j]);
        }
        auto dst=reinterpret_cast<std::uintptr_t>(y);
        const U bytes=8192u*b.rows;
        require(!(dst%4) && dst<=UINTPTR_MAX-bytes);
        auto separate=[&](const void* ptr,U n) {
            const auto src=reinterpret_cast<std::uintptr_t>(ptr);
            require(!(src%4) && src<=UINTPTR_MAX-n && (dst+bytes<=src || src+n<=dst));
        };
        separate(ids,32u*b.rows);
        separate(c,32u*b.rows);
        separate(x,bytes);
        std::vector<float> staging(2048u*b.rows);
        auto& op=*a.core;
        Verify guard(r,b,op.verify_plan);
        active=&guard;
        struct Reset {
            Verify *&slot;
            Hook& hook;
            Hook previous;
            ~Reset() { hook=previous; slot=nullptr; }
        } reset{active,op.verify_plan,op.verify_plan};
        require(claim(b,r));
        op.verify_plan=&verify;
        const int rc=a.run(p,b.layer,b.rows,ids,c,x,staging.data(),r.scalar);
        require(rc==0 && guard.visited && a.lease.sequence==b.sequence+1);
        std::memcpy(y,staging.data(),bytes);
        return 0;
    } catch (...) {
        // Session::invoke latches std::exception. Do not return a retryable miss.
        throw std::runtime_error("IQ61 terminal owner failure");
    }
};
} // namespace k2rt::iq61
