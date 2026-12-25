// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attached.hpp"
#include <thread>

namespace k2rt::iq5 {
// Caller-owned observations. Never fill these from ticket fields. Units are bytes
// and installed program counts for the two original Native96 domains.
struct Domain {
    u64 used,pending,resident,reserved,limit;
};
struct Physical {
    const void* parent;
    const void* session;
    u64 epoch,reservation,origin,capacity,address,sequence,slot;
    u64 allocations,code_bytes;
    std::array<u64,8> handles;
    std::array<Domain,2> domains;
};

// Check the actual caller destination before graph.evaluate substitutes a temporary.
// Apply to every protected parent span while the caller holds the attachment.
inline bool separate_output(const float* dst,std::size_t count,const void* base,std::size_t n) {
    const auto a=reinterpret_cast<std::uintptr_t>(dst);
    const auto b=reinterpret_cast<std::uintptr_t>(base);
    if (!a || !b || !n || !count || a%alignof(float) ||
        count>(UINTPTR_MAX-a)/sizeof(float) || n>UINTPTR_MAX-b) return false;
    return a<b ? count*sizeof(float)<=b-a : n<=a-b;
}

inline bool within(const Physical& v,const Projection& p) {
    if (!v.parent || !v.session || !v.epoch || !v.reservation || !v.sequence ||
        v.epoch!=p.header[5] || v.reservation!=p.header[6] ||
        v.sequence!=p.sequence || v.slot!=p.slot || !v.code_bytes ||
        !v.address || (v.address|v.origin|v.capacity)%256 ||
        v.address>=(1ULL<<36) || v.capacity>(1ULL<<36)-v.address ||
        v.capacity>(1ULL<<32)-(v.address&0xffffffffULL) ||
        v.origin>=v.capacity || !p.header[7] || p.header[7]>v.capacity-v.origin)
        return false;
    for (const auto& d:v.domains)
        if (!d.used || d.pending>=96 || d.used>96-d.pending || !d.resident ||
            d.reserved>d.limit || d.resident>d.limit-d.reserved) return false;
    if (v.domains[0].resident<v.capacity ||
        v.allocations<=v.domains[0].used+v.domains[1].used) return false;
    unsigned installed=0;
    for (unsigned j=0;j<v.handles.size();++j) {
        if (!v.handles[j]) continue;
        for (unsigned k=0;k<j;++k) if (v.handles[k]==v.handles[j]) return false;
        ++installed;
    }
    return installed>0 && installed<=v.domains[0].used;
}

// Invoke inside the original serialized Store.current. The parent must still
// authenticate inventory hashes, complete input, lease tail, source, oracle,
// live reservation and all external approvals. No permission or Use mutation.
template<class Whole>
bool physical(const Physical& v,const std::array<Domain,2>& approved,
              const Projection& p,const Batch& b,
              const Blocks& blocks,const Whole& group,const iq63::Use& cell) {
    for (unsigned i=0;i<2;++i) {
        const auto& now=v.domains[i];
        const auto& expected=approved[i];
        if (now.used!=expected.used || now.pending!=expected.pending ||
            now.resident!=expected.resident || now.reserved!=expected.reserved ||
            now.limit!=expected.limit) return false;
    }
    if (&cell!=&group.use || !(cell.at(Phase::ready)||cell.at(Phase::claimed)) ||
        !within(v,p) || !same(p,b,blocks) || group.identity!=p.identity ||
        group.tickets.size()!=blocks.size() || p.sequence>=UINT64_MAX-blocks.size())
        return false;
    for (std::size_t i=0;i<blocks.size();++i) {
        const auto& t=group.tickets[i];
        const auto& f=t.fields;
        const auto& z=blocks[i];
        const auto& w=p.windows[i];
        const auto& live=t.binding;
        if (t.route!=w.route || t.sha!=w.stream || t.evidence.session!=p.session ||
            t.block.row!=z.row || t.block.m!=z.m || t.block.wide!=z.wide ||
            t.block.bank!=z.bank || t.block.bytes!=z.bytes || t.block.size!=z.size ||
            t.reference.scalar || !t.reference.words || t.reference.launches!=w.calls ||
            t.reference.count<14ULL*w.calls || t.reference.count>20ULL*w.calls ||
            live.parent!=v.parent || live.session!=v.session ||
            live.thread!=std::this_thread::get_id() || live.generation!=v.epoch ||
            live.allocation!=v.reservation || live.origin!=v.origin ||
            live.capacity!=v.capacity || live.sequence!=v.sequence+i ||
            live.layer!=p.header[0] || live.rows!=z.m || live.experts!=p.header[2] ||
            live.gu!=p.header[3] || live.down!=p.header[4] || live.handles!=v.handles)
            return false;
        for (unsigned j=0;j<8;++j)
            if (f[j]!=(j==1 ? z.m : p.header[j]) || f[13+j]!=v.handles[j]) return false;
        if (f[8]!=v.sequence+i || f[9]!=v.slot || f[10]!=v.origin ||
            f[11]!=v.capacity || f[12]!=v.address || f[25]!=v.allocations ||
            f[26]!=v.code_bytes) return false;
        for (unsigned j=0;j<2;++j)
            if (f[21+2*j]!=v.domains[j].used || f[22+2*j]!=v.domains[j].pending)
                return false;
        u64 cursor=0;
        for (unsigned j=0;j<20;++j) {
            const unsigned at=27+4*j;
            const u64 size=z.bytes[j];
            if (!size || size>z.size || cursor>z.size || f[at]!=v.reservation ||
                f[at+1]!=v.origin+cursor+256 || f[at+2]!=size || f[at+3]!=v.capacity)
                return false;
            cursor+=(size+767)&~u64(255);
        }
        if (cursor!=z.size) return false;
    }
    return true;
}
} // namespace k2rt::iq5
