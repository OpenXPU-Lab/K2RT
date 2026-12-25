// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../iq58/iq_route.hpp"
#include "../iq63/evidence.hpp"

namespace k2rt::iq64 {
using iq_route::Batch;
using iq_route::Block;

// Parent-owned, immutable for one evaluation. No permission is conferred
// by this data structure. Verify must be the original one-shot owner.
struct Expected {
    std::uint64_t generation;
    unsigned layer;
    Block block;
    iq63::Evidence request;
};

// Pass directly as the synchronous offer in iq59host::Attachment::evaluate.
// The outer callback is already packed. Never submit a subset, call CPU,
// or publish into the frontend here.
template<class Lookup,class Verify>
int offer(const Batch& batch,const std::vector<Block>& blocks,float* tmp,
          Lookup lookup,Verify verify) noexcept try {
    if(blocks.size()!=1 || batch.rows<4 || batch.rows>32)return 1;
    const auto& b=blocks.front();
    if(!tmp || !batch.ids || !batch.coeff || !batch.x ||
       batch.id_count!=8*batch.rows || batch.coeff_count!=batch.id_count ||
       batch.x_count!=2048*batch.rows || b.row || b.m!=batch.rows || !b.wide)return -1;
    const Expected* expected=lookup(batch,b);
    if(!expected)return 1;
    const auto& e=expected->block;
    if(expected->generation!=batch.generation || expected->layer!=batch.layer ||
       e.row!=b.row || e.m!=b.m || e.wide!=b.wide || e.bank!=b.bank ||
       e.bytes!=b.bytes || e.size!=b.size)return -1;
    const int result=verify(expected->request,batch.layer,batch.rows,
                            batch.ids,batch.coeff,batch.x,tmp);
    return result==0 || result==1 ? result : -1;
} catch(...) { return -1; }
} // namespace k2rt::iq64
