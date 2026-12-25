#pragma once
// Optional C++17 descriptor builder. No allocation, ownership transfer, I/O
// or submission in this file. The existing Rust stream owner runs nodes.
#include "k2rt_tensor_pool.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace k2rt::w8_resident {
using Lease=k2rt_pool_lease_v1;
using Graph=std::array<k2rt_tensor_pool_op_v1,4>;
enum Slot : unsigned {
    gate, gate_max, down, down_max, constants, gamma, projection, projection_max,
    x, residual_in, ffn, sum, residual_out, normalized, projected,
    mlp_tmp, add_tmp, rms_tmp, fc_tmp, slot_count
};
using Sizes=std::array<uint64_t,slot_count>;
using Bindings=std::array<Lease,slot_count>;
struct Shape {
    uint32_t rows,width,inner,output;
    float epsilon;
};
constexpr uint64_t tile=64;
inline uint64_t pitch(uint64_t bytes){return ((bytes+255)&~uint64_t(255))+4096;}
inline bool immutable(Slot s){return s<x;}

inline int sizes(const Shape &shape,Sizes &out) noexcept {
    const uint64_t m=shape.rows,k=shape.width,n=shape.inner,q=shape.output;
    if(!m || m>tile || k<64 || k>65536 || (k&(k-1)) ||
       !n || n>65536 || n%64 || !q || q>262144 || q%64 ||
       k*2*n>INT32_MAX || k*q>INT32_MAX ||
       !std::isnormal(shape.epsilon) || shape.epsilon<=0) return K2RT_INVALID;
    auto factors=[](uint64_t rows){return 4352+4*tile*rows+4096;};
    const uint64_t span=m*std::max(k,2*n);
    out={2*n*k+4096,factors(2*n),k*n+4096,factors(k),
         2*pitch(4*tile*n),2*k,q*k+4096,factors(q),
         2*m*k,2*m*k,2*m*k,4*m*k,2*m*k,2*m*k,2*m*q,
         4352+4*pitch(4*span)+2*pitch(2*span),
         2*pitch(4*m*k),2*pitch(4*m*k)+pitch(4*k)+3*pitch(4*m),
         4352+2*pitch(4*m*q)};
    return K2RT_OK;
}

// Only the rounded residual and projection are needed across graph calls.
// Keep individual slots alive for explicit diagnostics, never alias storage.
inline int build(const Shape &s,const Bindings &v,Graph &output) noexcept {
    Sizes bytes{};
    if(sizes(s,bytes))return K2RT_INVALID;
    for(unsigned j=0;j<slot_count;++j) {
        if(!v[j].id || v[j].reserved)return K2RT_INVALID;
        if(v[j].pd!=v[0].pd || v[j].owner!=v[0].owner ||
           v[j].generation!=v[0].generation)return K2RT_OWNER;
        for(unsigned i=0;i<j;++i)if(v[j].id==v[i].id)return K2RT_INVALID;
    }
    Graph g{};
    auto &a=g[0],&b=g[1],&c=g[2],&d=g[3];
    a.op=K2RT_TENSOR_MLP_W8A16;
    a.shape[0]=s.rows;a.shape[1]=s.inner;a.shape[2]=s.width;a.shape[3]=tile;
    a.leases[0]=v[x];a.leases[1]=v[gate];a.leases[2]=v[gate_max];
    a.leases[3]=v[down];a.leases[4]=v[down_max];a.leases[5]=v[constants];
    a.leases[6]=v[mlp_tmp];a.leases[7]=v[ffn];
    b.op=K2RT_TENSOR_ADD_F16_F32;
    b.shape[0]=s.rows;b.shape[1]=s.width;
    b.leases[0]=v[ffn];b.leases[1]=v[residual_in];b.leases[6]=v[add_tmp];b.leases[7]=v[sum];
    c.op=K2RT_TENSOR_RMS_F32_F16;
    c.shape[0]=s.rows;c.shape[1]=s.width;c.params[0]=s.epsilon;
    c.leases[0]=v[sum];c.leases[1]=v[gamma];c.leases[5]=v[residual_out];
    c.leases[6]=v[rms_tmp];c.leases[7]=v[normalized];
    d.op=K2RT_TENSOR_FC_W8A16;
    d.shape[0]=s.rows;d.shape[1]=s.output;d.shape[2]=s.width;d.shape[3]=tile;
    d.leases[0]=v[normalized];d.leases[1]=v[projection];d.leases[2]=v[projection_max];
    d.leases[6]=v[fc_tmp];d.leases[7]=v[projected];
    output=g;
    return K2RT_OK;
}
}
