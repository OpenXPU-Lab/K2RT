// SPDX-License-Identifier: Apache-2.0
// This code simulates SET_ROWS and verifies actual Flash input memory. The
// output markers check addressing and visibility only, not softmax quality.
#include "k2rt_kv_session.h"
namespace {
bool observing=false;
unsigned where=0, capacity=0, plane_index=0, source_size=0, set_calls=0, fail_set=0;
uint16_t expected[3][2][1024]{};
struct ViewWitness {
    unsigned ne[4], nb[4], span, dtype;
    void check(const kunlun::Tensor4Layout &t) const {
        uint64_t bytes=t.type==kunlun::InputType::f16?2:4;
        assert(dtype==(bytes==2?1u:2u));
        for(unsigned i=0;i<4;++i) {
            assert(ne[i]==unsigned(t.ne[i]) && nb[i]==unsigned(t.nb[i]));
            bytes+=(ne[i]-1)*nb[i];
        }
        assert(span==bytes);
    }
    void bind(k2rt_flash_view_v1 &v) const {
        for(unsigned i=0;i<4;++i) {v.ne[i]=ne[i]; v.nb[i]=nb[i];}
        v.dtype=dtype;
        v.span_bytes=span;
    }
};
struct AppendWitness {
    unsigned d, type, cap, layer, pos, rows, epoch, mask_from_k;
    ViewWitness source, views[5];
};
const AppendWitness bindings[]={
#include "kv-bindings.inc"
};
const AppendWitness *active_binding=nullptr;
uint16_t half_marker(float f) {
    assert(f==1 || f==2 || f==4 || f==8);
    return f==1?0x3c00:f==2?0x4000:f==4?0x4400:0x4800;
}
void observe(const void *k,const void *v,const void *mask,void *y,const kunlun::Flash4Layout &f) {
    unsigned m=f.q.ne[1], s=f.k.ne[1];
    assert(m && s==((where+m+255)/256)*256 && s<=capacity);
    assert(f.mask.nb[1]==int(capacity*8) && f.mask.nb[0]==4 && f.mask.ne[0]==int(s));
    assert(f.v.nb[1]==512 && f.k.nb[1]==512 && f.k.nb[2]==2*f.k.ne[0]);
    assert(uintptr_t(v)-uintptr_t(k)==512*capacity);
    if(active_binding) {
        const auto *a=active_binding;
        assert(uintptr_t(mask)-uintptr_t(k)==a->mask_from_k);
        a->views[0].check(f.q);
        a->views[1].check(f.k);
        a->views[2].check(f.v);
        a->views[3].check(f.mask);
        a->views[4].check(f.y);
    }
    for(unsigned z=0;z<2;++z) for(unsigned col=0;col<s;++col) {
        auto row=static_cast<const uint16_t*>(z?v:k)+256*col;
        for(unsigned i=0;i<256;++i) assert(row[i]==expected[plane_index][z][col]);
    }
    for(unsigned row=0;row<m;++row) {
        auto mask_row=static_cast<const float*>(mask)+row*2*capacity;
        for(unsigned col=0;col<s;++col) {
            const auto x=mask_row[col];
            assert(col<=where+row ? x==0.f && !std::signbit(x) : x==-std::numeric_limits<float>::infinity());
        }
        std::fill_n(static_cast<float*>(y)+2048*row,2048,float(expected[plane_index][1][where+row]));
    }
}
}
namespace kunlun {
void select(int dev) { assert(dev==0 && !selected); }
bool set_rows_f16(Kernel &,int pd,void *dst,size_t db,const void *src,size_t sb,
                   const void *idx,size_t ib,const SetRowsLayout &p) {
    assert(observing && !pd && within(dst,db) && within(src,sb) && within(idx,ib));
    assert(p.width==256 && p.dim2==1 && p.dim3==1 && p.destination_rows==int(capacity));
    assert(p.source_bytes==4 && source_size==4 && p.index_bytes==4 && ib==size_t(p.rows)*4);
    assert(sb==ib*256 && db==512*capacity && p.source_stride[1]==1024 && p.destination_stride[0]==512);
    for(int i=0;i<p.rows;++i) {
        const int target=static_cast<const int*>(idx)[i];
        assert(target==int(where)+i);
        for(int j=0;j<256;++j)
            static_cast<uint16_t*>(dst)[target*256+j]=half_marker(static_cast<const float*>(src)[i*256+j]);
    }
    return ++set_calls!=fail_set;
}
}
