// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../iq59/graph.hpp"
#include "../iq65/ordered.hpp"

namespace k2rt::iq5 {
using iq_route::Batch;
using iq_route::Block;
using iq_route::u64;
using iq65::Blocks;
using iq59host::Result;
using iq63::Phase;

struct Slot { unsigned block,local,expert,partial; };
struct Window {
    Block block;
    unsigned calls;
    std::string route,stream;
};
struct Projection {
    std::array<u64,8> header{};
    std::string identity,session;
    u64 sequence=0,slot=0;
    std::vector<Window> windows;
    std::vector<Slot> slots;
};

// Equality check against the live Registry choice. Do not form new groups.
inline bool same(const Projection& p,const Batch& b,const Blocks& blocks) {
    if (p.header[0]!=b.layer || p.header[1]!=b.rows || p.header[5]!=b.generation ||
        p.slots.size()!=b.id_count || b.id_count!=8*b.rows || !b.ids ||
        p.windows.size()!=blocks.size() || blocks.empty()) return false;
    unsigned first=0;
    for (unsigned i=0;i<blocks.size();++i) {
        const auto& z=blocks[i];
        const auto& w=p.windows[i];
        const auto& e=w.block;
        if (z.row!=first || z.m<4 || z.m>32 || z.m>b.rows-first || !z.wide ||
            z.row!=e.row || z.m!=e.m || z.wide!=e.wide || z.bytes!=e.bytes ||
            z.size!=e.size || z.size>p.header[7] || z.bank!=e.bank ||
            w.calls!=z.launches(false) || z.launches(true)>=2048) return false;
        unsigned partial=0;
        for (auto expert:z.bank) {
            unsigned before=partial;
            for (unsigned j=0;j<8*z.m;++j) {
                const unsigned global=8*first+j;
                if (b.ids[global]!=expert) continue;
                const auto& s=p.slots[global];
                if (s.block!=i || s.local!=j || s.expert!=unsigned(expert) ||
                    s.partial!=partial++) return false;
            }
            if (before==partial) return false;
        }
        if (partial!=8*z.m) return false;
        first+=z.m;
    }
    return first==b.rows;
}

// Use only inside the parent's serialized attachment scope. Pass the original
// Callback<Store>::call and its context, never a freshly constructed Use.
// authenticate verifies independent installed records, full route and stream
// hashes, model, session/sequence, slot, reservation and the identity of use.
// The original callback owns claim, submit, retirement and result validation.
using Call=int(*)(void*,const Batch&,const Blocks&,float*) noexcept;
template<class Piece,class Authenticate,class CPU>
Result evaluate(iq59host::Attachment& graph,const iq59host::Wire& live,
                const Projection& p,const iq63::Use& use,const Batch& batch,
                float* out,std::size_t words,void* context,Call call,
                Piece piece,Authenticate authenticate,CPU cpu) noexcept try {
    if (!context || !call || !use.at(Phase::ready) || !p.sequence ||
        batch.rows<4 || batch.rows>64 || words!=2048*batch.rows || !out ||
        batch.id_count!=8*batch.rows || batch.coeff_count!=batch.id_count ||
        batch.x_count!=words || p.windows.empty() || p.windows.size()>batch.rows/4 ||
        p.slot>=(1ULL<<32) || p.sequence>=UINT64_MAX-p.windows.size() ||
        p.header[0]!=batch.layer || p.header[1]!=batch.rows ||
        p.header[5]!=batch.generation || p.header[2]<8 || p.header[2]>256 ||
        !((p.header[3]==22 && (p.header[4]==22 || p.header[4]==18)) ||
          (p.header[3]==18 && p.header[4]==18))) return Result::stop;
    const auto dst=reinterpret_cast<std::uintptr_t>(out);
    const auto separate=[&](const void* data,std::size_t size) {
        const auto src=reinterpret_cast<std::uintptr_t>(data);
        return src && src<=UINTPTR_MAX-size && dst<=UINTPTR_MAX-4*words &&
               (dst<src ? src-dst>=4*words : dst-src>=size);
    };
    if (!separate(batch.ids,4*batch.id_count) || !separate(batch.coeff,4*batch.coeff_count) ||
        !separate(batch.x,4*words)) return Result::stop;
    for (unsigned i=0;i<p.header.size();++i)
        if (iq59host::field(live,i)!=p.header[i]) return Result::stop;
    auto offer=[&](const Batch& b,const Blocks& blocks,float* tmp) {
        if (!use.at(Phase::ready) || !same(p,b,blocks) ||
            !authenticate(p,live,b,blocks,use) || !use.at(Phase::ready)) return -1;
        const int rc=call(context,b,blocks,tmp);
        if (!rc && use.at(Phase::retired)) return 0;
        if (rc==1 && use.at(Phase::ready)) return 1;
        return -1;
    };
    auto fallback=[&](const Batch& b,float* tmp) {
        return use.at(Phase::ready) && cpu(b,tmp) && use.at(Phase::ready);
    };
    return graph.evaluate(batch,out,words,piece,offer,fallback);
} catch (...) { return Result::stop; }
} // namespace k2rt::iq5
