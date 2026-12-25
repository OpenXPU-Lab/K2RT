// SPDX-License-Identifier: Apache-2.0
// CI stand-in. No binary layout compatibility with Common.
#include <vector>
namespace kunlun {
struct First56Counts { uint64_t m1,pp,ready,done,handoffs; };
First56Counts common_q4_counts56();
struct CommonQ4ActivationChunk {
    const void *values,*scales;
    int first,rows,padded_rows,kp,components;
    size_t values_bytes,scales_bytes;
};
struct CommonQ4ActivationLease {
    CommonQ4Workspace *ws=nullptr;
    const void *input=nullptr;
    uint64_t generation=0;
    int rows=0;
    mutable unsigned calls=0;
    std::vector<uint32_t> values,scales;
    bool matches(int,int,int,InputType,uint64_t) const;
    size_t chunks() const { return ws ? 1 : 0; }
    CommonQ4ActivationChunk chunk(size_t) const;
};
bool common_q4_prepare(CommonQ4Workspace &,int,const void *,int,int,InputType,uint64_t,CommonQ4ActivationLease &);
bool common_q4_matmul_shared(CommonQ4Workspace &,int,void *,const CommonQ4Weight &,const CommonQ4ActivationLease &,uint64_t);
// 1 false prepare, 2..4 false at member, 5 successful prepare with bad epoch,
// 6 missing completion after first write, 7 cold exception, 8 missing ready,
// 9 alias of input, 10 bad final prepared_chunks (at member two).
extern thread_local unsigned fault66;
extern thread_local bool decline66;
}
