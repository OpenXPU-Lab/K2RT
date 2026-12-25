// SPDX-License-Identifier: Apache-2.0
#include "k2rt_dense_group56.h"
// Owned by one Dense context. Identity only, no ownership transfer.
struct Ticket57 {
    bool active=false;
    uint32_t rows=0,columns=0,left=0;
    uint64_t generation=0,lease=0;
    k2rt_dense_span_v1 x{};
    k2rt_dense_root_v1 root{};
    void capture(const k2rt_dense_group56 &p,k2rt_dense_root_v1 token){
        rows=p.rows;columns=p.columns;left=columns==2048?2:1;
        generation=p.generation;lease=uintptr_t(p.lease);
        x=p.x;root=token;
    }
    bool admits(const k2rt_dense_group56 &p,k2rt_dense_root_v1 token) const {
        return active && left && p.rows==rows && p.generation==generation &&
          p.columns==(columns==2048?256:columns) && lease==uintptr_t(p.lease) &&
          token.owner==root.owner && token.id==root.id &&
          p.x.base==x.base && p.x.offset==x.offset && p.x.bytes==x.bytes &&
          !p.x.pd && !p.x.reserved;
    }
};
