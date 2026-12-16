/* SPDX-License-Identifier: Apache-2.0 */
#include "chain.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>

int main() {
    static_assert(sizeof(k2rt_v04_graph_command) == 600);
    static_assert(sizeof(k2rt46_gdn_view_v1) == 48);
    constexpr uint64_t lengths[] = {8192,49152,256,16384,8192,12582912,3538944,262144,
                                    8388608,2097152,9216,8192,64,262144,1024};
    for (unsigned pd : {0U, 1U}) {
        k2rt46_gdn_binding_v1 binding{sizeof(binding),pd,K2RT46_GDN_IMAGES_SHA256,{21,22,23,24,25}};
        std::array<k2rt46_gdn_view_v1,K2RT46_GDN_VIEW_COUNT> views{};
        uint64_t offset = 256;
        for (unsigned role = 0; role < views.size(); ++role) {
            views[views.size()-1-role] = {sizeof(views[0]),role,pd,0,71,offset,lengths[role],1ULL<<28};
            offset += (lengths[role]+255)&~255ULL;
        }
        std::array<k2rt_v04_graph_command,10> records;
        std::memset(records.data(),0x5a,sizeof(records));
        const auto initial = records;
        auto build = [&](unsigned segment, unsigned slot, unsigned capacity) {
            return k2rt46_gdn_build_v1(&binding,views.data(),views.size(),segment,
                                      records.data()+slot,capacity);
        };
        assert(build(K2RT46_GDN_FRONT,0,3)==K2RT41_OK);
        assert(build(K2RT46_GDN_BACK,7,3)==K2RT41_OK);
        assert(!std::memcmp(records.data()+3,initial.data()+3,4*sizeof(records[0])));
        assert(!std::memcmp(records.data()+9,initial.data()+9,sizeof(records[0])));
        for (unsigned index=0; index<5; ++index) {
            const auto &cmd=records[index<3 ? index : index+4];
            assert(cmd.kind==K2RT_V04_GRAPH_LAUNCH && cmd.pd==pd && cmd.id==21+index);
            assert(!cmd.dst_pd && !cmd.offset && !cmd.dst_id && !cmd.dst_offset && !cmd.bytes);
            for (unsigned i=cmd.arg_count;i<K2RT_V04_ARGS;++i) {
                const auto &arg=cmd.args[i];
                assert(!arg.kind && !arg.value && !arg.offset && !arg.bytes && !arg.reserved);
            }
        }
        assert(records[2].args[3].value==2048 && records[2].args[4].value==64);
        assert(records[7].args[4].kind==K2RT_V04_U32 && !records[7].args[4].value);
        const auto ok = records;
        auto rejects = [&] {
            assert(build(K2RT46_GDN_FRONT,0,3)==K2RT41_INVALID);
            assert(build(K2RT46_GDN_BACK,7,2)==K2RT41_INVALID);
            assert(!std::memcmp(records.data(),ok.data(),sizeof(records)));
        };
        assert(build(K2RT46_GDN_FRONT,0,2)==K2RT41_INVALID);
        assert(build(K2RT46_GDN_BACK,7,1)==K2RT41_INVALID);
        assert(build(0,0,3)==K2RT41_INVALID);
        assert(k2rt46_gdn_build_v1(&binding,views.data(),14,K2RT46_GDN_FRONT,records.data(),3)==K2RT41_INVALID);
        assert(k2rt46_gdn_build_v1(nullptr,views.data(),15,K2RT46_GDN_FRONT,records.data(),3)==K2RT41_INVALID);
        assert(k2rt46_gdn_build_v1(&binding,nullptr,15,K2RT46_GDN_FRONT,records.data(),3)==K2RT41_INVALID);
        assert(k2rt46_gdn_build_v1(&binding,views.data(),15,K2RT46_GDN_FRONT,nullptr,3)==K2RT41_INVALID);
        assert(!std::memcmp(records.data(),ok.data(),sizeof(records)));
        const auto original_binding=binding;
        binding.size=0; rejects(); binding=original_binding;
        binding.pd=2; rejects(); binding=original_binding;
        binding.manifest_sha256=nullptr; rejects(); binding=original_binding;
        binding.manifest_sha256=""; rejects(); binding=original_binding;
        binding.manifest_sha256=K2RT46_GDN_IMAGES_SHA256 "a"; rejects(); binding=original_binding;
        binding.kernels[4]=0; rejects(); binding=original_binding;
        binding.kernels[3]=binding.kernels[0]; rejects(); binding=original_binding;
        const auto original_view=views[0];
        views[0].size=0; rejects(); views[0]=original_view;
        views[0].role=views.size(); rejects(); views[0]=original_view;
        views[0].role=views[1].role; rejects(); views[0]=original_view;
        views[0].pd=1-pd; rejects(); views[0]=original_view;
        views[0].reserved=1; rejects(); views[0]=original_view;
        views[0].id=0; rejects(); views[0]=original_view;
        views[0].bytes--; rejects(); views[0]=original_view;
        views[0].offset++; rejects(); views[0]=original_view;
        views[0].offset=views[1].offset; rejects(); views[0]=original_view;
        views[0].allocation_bytes++; rejects(); views[0]=original_view;
        views[0].allocation_bytes=views[0].offset+views[0].bytes-1; rejects(); views[0]=original_view;
        views[0].id++; views[0].offset=UINT64_MAX&~255ULL; views[0].allocation_bytes=UINT64_MAX;
        rejects(); views[0]=original_view;
        // Equal subview offsets on genuinely different allocations are valid.
        views[0].id++; views[0].offset=views[1].offset;
        assert(build(K2RT46_GDN_BACK,7,2)==K2RT41_OK);
    }
    std::puts("GDN46 native command build: both PDs, four preserved middle slots, full negative suite");
}
