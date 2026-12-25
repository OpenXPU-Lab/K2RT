// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <memory>
namespace iq59 {
struct Token {
    void* table;
    std::uint64_t epoch, reservation, capacity;
    void (*hold)(void*);
    void (*drop)(void*);
    bool (*live)(void*,std::uint64_t,std::uint64_t,std::uint64_t);
};
struct Lease {
    Token token;
    explicit Lease(Token t):token(t){token.hold(token.table);}
    Lease(const Lease&)=delete;
    Lease& operator=(const Lease&)=delete;
    ~Lease(){token.drop(token.table);}
    static bool valid(const Token& k) {
        return k.table && k.epoch && k.reservation && k.capacity && k.hold && k.drop &&
               k.live && k.live(k.table,k.epoch,k.reservation,k.capacity);
    }
    using Ptr=std::shared_ptr<const Lease>;
    static bool reuse(const Ptr& cached,const Ptr& now) {
        if(!cached || !now)return !cached && !now;
        auto& a=cached->token;
        auto& b=now->token;
        return a.table==b.table && a.epoch==b.epoch && a.reservation==b.reservation &&
               a.capacity==b.capacity && a.live==b.live && a.hold==b.hold && a.drop==b.drop && valid(b);
    }
};
}
