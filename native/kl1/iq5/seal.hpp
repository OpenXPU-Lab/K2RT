// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "physical.hpp"

namespace k2rt::iq5 {
struct Part {
    iq63::Evidence proof;
    std::array<std::string,20> gold;
    std::string route,stream;
    std::size_t words;
    unsigned calls;
};
struct Seal {
    iq59host::Wire wire{};
    std::string identity;
    std::array<Domain,2> domains{};
    std::array<std::string,3> input{};
    std::vector<Part> parts;
};

// Host verification only. Requires pinned, immutable, readable storage of the
// indicated lengths, little-endian words and an independently trusted Seal.
// Use the existing parent digest. Do not hash native pointers or struct padding.
// Mandatory before Registry.choose: an ineligible batch can go directly to CPU
// without reaching the offer callback. Authenticate before either branch.
template<class Digest>
bool authentic_input(const Seal& s,const Projection& p,const iq59host::Wire& live,
                     const Batch& b,Digest digest) {
    if (s.wire!=live || s.identity.size()!=64 || s.identity!=p.identity ||
        b.rows<4 || b.rows>64 || b.layer!=p.header[0] || b.rows!=p.header[1] ||
        b.generation!=p.header[5] || !b.ids || !b.x || !b.coeff ||
        b.id_count!=8*b.rows || b.x_count!=2048*b.rows || b.coeff_count!=8*b.rows)
        return false;
    for (unsigned i=0;i<8;++i)
        if (iq59host::field(live,i)!=p.header[i]) return false;
    return digest(b.ids,b.id_count*4)==s.input[0] &&
           digest(b.coeff,b.coeff_count*4)==s.input[1] &&
           digest(b.x,b.x_count*4)==s.input[2];
}

template<class Whole,class Digest>
bool authentic(const Seal& s,const Projection& p,const iq59host::Wire& live,
               const Batch& b,const Blocks& blocks,const Whole& group,
               const iq63::Use& cell,Digest digest) {
    if (!cell.at(Phase::ready) || &cell!=&group.use ||
        !authentic_input(s,p,live,b,digest) || group.identity!=s.identity ||
        s.parts.size()!=blocks.size() || s.parts.size()!=group.tickets.size() ||
        !same(p,b,blocks)) return false;
    for (std::size_t i=0;i<s.parts.size();++i) {
        const auto& expected=s.parts[i];
        const auto& t=group.tickets[i];
        const auto& r=t.reference;
        if (!t.evidence.same(expected.proof) || t.evidence.session!=p.session ||
            t.gold!=expected.gold || t.sha!=expected.stream || t.route!=expected.route ||
            t.sha!=p.windows[i].stream || t.route!=p.windows[i].route ||
            !r.words || r.scalar || r.count!=expected.words || r.launches!=expected.calls ||
            r.launches!=p.windows[i].calls || !r.launches || r.launches>=2048 ||
            r.count<14ULL*r.launches || r.count>20ULL*r.launches ||
            digest(r.words,r.count*8)!=expected.stream) return false;
    }
    return cell.at(Phase::ready);
}

// Use at the graph boundary with the original, already authenticated owner.
// Protect the final caller destination before Binding substitutes a temporary.
// The parent additionally checks other protected spans and its live policy.
template<class Whole,class Piece,class Digest,class CPU>
Result evaluate_sealed(iq59host::Attachment& graph,const iq59host::Wire& live,
        const Seal& seal,const Projection& p,const Whole& group,const Batch& b,
        float* dst,std::size_t words,const void* anchor,std::size_t anchor_bytes,
        void* context,Call call,Piece piece,Digest digest,CPU cpu) noexcept try {
    if (!separate_output(dst,words,anchor,anchor_bytes) ||
        !group.use.at(Phase::ready) || !authentic_input(seal,p,live,b,digest))
        return Result::stop;
    auto check=[&](const auto& view,const auto& wire,const auto& batch,
                   const auto& blocks,const auto& use) {
        return authentic(seal,view,wire,batch,blocks,group,use,digest);
    };
    return evaluate(graph,live,p,group.use,b,dst,words,context,call,piece,check,cpu);
} catch (...) { return Result::stop; }
} // namespace k2rt::iq5
