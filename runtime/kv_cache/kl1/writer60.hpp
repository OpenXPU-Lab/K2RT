// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <kunlun/k200.h>

namespace k2rt60 {
// Owner preflights both sides, retains roots, holds runtime_mutex and
// selects a live PD0 context. src is tight [m,width], dst begins at row 0.
// indices is the start of immutable device i32[cap] = 0..cap-1.
// A false result may follow a partial write. Do not retry or publish.
inline bool writer(kunlun::Kernel &kernel, void *dst, const void *src, const void *indices,
                   uint32_t cap, uint32_t pos, uint32_t m, uint32_t width, uint32_t source_bytes) {
    static_assert(sizeof(kunlun::SetRowsLayout)==22*sizeof(int) && sizeof(int)==4);
    if (!cap || cap>1024 || pos>=cap || !m || m>129 || m>cap-pos || width!=256 ||
        (source_bytes!=2 && source_bytes!=4)) return false;
    const auto d=reinterpret_cast<uintptr_t>(dst), s=reinterpret_cast<uintptr_t>(src),
               i=reinterpret_cast<uintptr_t>(indices);
    const size_t db=size_t(cap)*width*2, sb=size_t(m)*width*source_bytes, ib=size_t(cap)*4;
    if (!d || !s || !i || d%2 || s%source_bytes || i%4 ||
        d>UINTPTR_MAX-db || s>UINTPTR_MAX-sb || i>UINTPTR_MAX-ib ||
        (d<s+sb && s<d+db) || (d<i+ib && i<d+db) || (s<i+ib && i<s+sb)) return false;
    kunlun::select(0);
    if (source_bytes==2) {
        const int rc=kunlun::copy(reinterpret_cast<void*>(d+size_t(pos)*width*2),src,
                                  sb,kunlun::device_to_device);
        const int completion=kunlun::wait();
        return rc==0 && completion==0;
    }
    const int w=int(width),r=int(m),c=int(cap);
    const kunlun::SetRowsLayout layout{w,r,1,1,{4,4*w,4*w*r,4*w*r},
        {2*w,2*w*c,2*w*c},{4,4*r,4*r},{1,1},4,4,c,0,0,0};
    return kunlun::set_rows_f16(kernel,0,dst,db,src,sb,
        reinterpret_cast<const void*>(i+size_t(pos)*4),size_t(m)*4,layout);
}
} // namespace k2rt60
