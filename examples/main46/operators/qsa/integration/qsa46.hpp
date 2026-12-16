// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace qsa46 {
constexpr unsigned rows=8, slots=32, dim=256, heads=16, kv_heads=2;
using Metadata=std::array<std::uint32_t,48>;
struct alignas(256) Panel {
    alignas(256) std::array<float,rows*heads*dim> q{};
    alignas(256) std::array<float,kv_heads*slots*dim> k{},v{};
    alignas(256) std::array<float,rows*slots> mask{};
    alignas(256) Metadata qk{},sm{},pv{};
    alignas(256) std::array<float,rows*heads*slots> scores{},prob{};
    alignas(256) std::array<float,rows*heads*dim> y{};
};
inline void config(Panel &p) {
    constexpr std::array<std::uint32_t,4> yd{dim,rows,heads,1}, sd{slots,rows,heads,1},
        ys{4,4*dim,4*dim*rows,4*dim*rows*heads}, ss{4,4*slots,4*slots*rows,4*slots*rows*heads},
        ks{4,4*dim,4*slots*dim,4*slots*dim*kv_heads}, vs{4,4*slots,4*dim*slots,4*dim*slots*kv_heads},
        ms{4,4*slots,4*slots*rows,4*slots*rows}, mn{slots,rows,1,1}, one{1,1,1,1}, zero{};
    const auto set=[](Metadata &m, const auto &dd, const auto &a, const auto &b,const auto &y,
                      const auto &mask,const auto &mask_ne,unsigned k,unsigned n,unsigned mm,bool sm) {
        m={};
        const std::array<std::array<std::uint32_t,4>,6> fields{dd,a,b,y,mask,mask_ne};
        for (unsigned i=0;i<fields.size();++i)
            for (unsigned j=0;j<4;++j) m[4*i+j]=fields[i][j];
        m[26]=kv_heads;
        m[27]=1;
        m[28]=k;
        m[29]=n;
        m[30]=mm;
        m[32]=sm?0x3d800000:0;
    };
    set(p.qk,sd,ks,ys,ss,zero,one,dim,slots,rows,false);
    set(p.sm,sd,ss,zero,ss,ms,mn,0,0,0,true);
    set(p.pv,yd,vs,ss,ys,zero,one,slots,dim,rows,false);
}

struct Merge {
    std::array<double,rows*heads> peak{}, mass{};
    std::array<double,rows*heads*dim> total{};
    void add(const Panel &p,unsigned row) {
        for (unsigned h=0;h<heads;++h) {
            const auto at=h*rows+row;
            const auto *scores=p.scores.data()+slots*at;
            const auto *mask=p.mask.data()+slots*row;
            double block=-std::numeric_limits<double>::infinity();
            for (unsigned i=0;i<slots;++i)
                if (mask[i]==0.0f) block=std::max(block,scores[i]/16.0);
            double local=0;
            for (unsigned i=0;i<slots;++i)
                if (mask[i]==0.0f) local+=std::exp(scores[i]/16.0-block);
            const auto scale=mass[at]>0?std::max(peak[at],block):block;
            const auto old=mass[at]>0?std::exp(peak[at]-scale):0;
            const auto now=std::exp(block-scale)*local;
            for (unsigned i=0;i<dim;++i)
                total[at*dim+i]=old*total[at*dim+i]+now*p.y[at*dim+i];
            peak[at]=scale;
            mass[at]=old*mass[at]+now;
        }
    }
};

// The keys selected by separate query rows may be nonadjacent in the cache.
// Build one sorted union and share its physical K/V layout across all heads.
template<typename Q,typename K,typename V>
bool pack(Panel &p,unsigned live,unsigned key_extent,
          const std::array<std::vector<unsigned>,rows>& keys,Q read_q,K read_k,V read_v) {
    if (!live || live>rows || !key_extent || key_extent>262144) return false;
    std::vector<unsigned> active;
    for (unsigned r=0;r<live;++r) {
        if (keys[r].empty()) return false;
        for (const auto cell:keys[r]) {
            if (cell>=key_extent) return false;
            if (std::find(active.begin(),active.end(),cell)==active.end()) {
                if (active.size()==slots) return false;
                active.push_back(cell);
            }
        }
    }
    std::sort(active.begin(),active.end());
    p.mask.fill(-std::numeric_limits<float>::infinity());
    for (unsigned r=live;r<rows;++r) p.mask[r*slots]=0;
    for (unsigned r=0;r<live;++r)
        for (const auto cell:keys[r])
            p.mask[r*slots+static_cast<unsigned>(std::lower_bound(active.begin(),active.end(),cell)-active.begin())]=0;
    for (unsigned h=0;h<heads;++h)
        for (unsigned r=0;r<live;++r)
            for (unsigned i=0;i<dim;++i) {
                const float value=read_q(i,h,r);
                if (!std::isfinite(value)) return false;
                p.q[(h*rows+r)*dim+i]=value;
            }
    for (unsigned h=0;h<kv_heads;++h)
        for (unsigned c=0;c<active.size();++c)
            for (unsigned i=0;i<dim;++i) {
                const float k=read_k(i,h,active[c]),v=read_v(i,h,active[c]);
                if (!std::isfinite(k)||!std::isfinite(v)) return false;
                p.k[(h*slots+c)*dim+i]=k;
                p.v[(h*dim+i)*slots+c]=v;
            }
    config(p);
    return true;
}
}
