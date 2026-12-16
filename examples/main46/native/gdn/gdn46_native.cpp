#include <cstdio>
// SPDX-License-Identifier: Apache-2.0
#include "gdn46_native.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <iterator>
#include <limits>

namespace gdn46 {
namespace {
struct Arg { uint8_t kind, region; uint32_t value, bytes; };
struct Command { uint8_t image, count; Arg args[K2RT_V04_ARGS]; };
struct Shape {
    const char* front;
    const char* back;
    const Region* regions;
    std::size_t nregions;
    const uint8_t* status;
    std::size_t nstatus;
    const Command* command[2];
    std::size_t count;
};
#include "gdn46_data.inc"
static_assert(K2RT_V04_ARGS == 17);
static_assert(std::size(images)==image_count);
static_assert(std::size(layers)==30);

bool valid(View x) noexcept {
    return x.id && x.bytes && (x.offset&255)==0 && x.bytes<=UINT64_MAX-x.offset;
}
bool overlap(View a, View b) noexcept {
    return a.id==b.id && a.offset<b.offset+b.bytes && b.offset<a.offset+a.bytes;
}
View subview(const View (&all)[arena_count], const Layer& l, const Region& r) noexcept {
    auto parent=all[r.arena];
    const uint64_t start=l.base[r.arena]+r.offset;
    if (!valid(parent) || start>parent.bytes || r.bytes>parent.bytes-start)
        return {};
    return {parent.id,parent.offset+start,r.bytes};
}
bool idle(const k2rt_v04_report& report, unsigned pd) noexcept {
    const unsigned bit=1u<<pd;
    return (report.pd_mask&bit) && (report.pinned_mask&bit)
        && !report.pending_mask && !report.ambiguous_mask && !report.failed && !report.closing;
}
}

const Layer* get_layer(unsigned il) noexcept {
    for (const auto& item : layers)
        if (item.id==il) return &item;
    return nullptr;
}
const Region* regions(unsigned il, std::size_t& count) noexcept {
    const auto* l=get_layer(il);
    count=l ? shapes[l->shape].nregions : 0;
    return l ? shapes[l->shape].regions : nullptr;
}
const Image* image_specs() noexcept { return images; }
const uint64_t* arena_bytes(unsigned pd) noexcept { return pd<2 ? capacities[pd] : nullptr; }
View region_view(const View (&arena)[arena_count], unsigned il, const char* role) noexcept {
    const auto* l=get_layer(il);
    if (!l || !role) return {};
    const auto& shape=shapes[l->shape];
    for (std::size_t i=0;i<shape.nregions;++i)
        if (std::strcmp(shape.regions[i].role,role)==0)
            return subview(arena,*l,shape.regions[i]);
    return {};
}

bool Native::configure(k2rt_v04_session* session, unsigned pd, const View (&arenas)[arena_count],
                       const uint64_t (&handles)[image_count]) noexcept {
    if (session_ || !session || pd>=2) return false;
    for (unsigned i=0;i<arena_count;++i) {
        if (!valid(arenas[i]) || arenas[i].bytes<capacities[pd][i]) return false;
        for (unsigned j=0;j<i;++j)
            if (overlap(arenas[i],arenas[j])) return false;
    }
    for (unsigned i=0;i<image_count;++i)
        if (!handles[i] || std::find(handles,handles+i,handles[i])!=handles+i) return false;
    std::copy(std::begin(arenas),std::end(arenas),arenas_);
    std::copy(std::begin(handles),std::end(handles),handles_);
    pd_=pd;
    session_=session;
    return true;
}
View Native::view(unsigned layer, const char* role) const noexcept {
    const auto* l=get_layer(layer);
    return l && l->pd==pd_ && session_ ? region_view(arenas_,layer,role) : View{};
}
k2rt_status Native::transfer(unsigned layer, const char* role, const void* src, void* dst) noexcept {
    const auto v=view(layer,role);
    if (retire_) return K2RT_FAILED;
    if (!v.id || bool(src)==bool(dst)) return K2RT_INVALID;
    const auto rc=src ? k2rt_v04_upload(session_,pd_,v.id,v.offset,src,v.bytes)
                      : k2rt_v04_download(session_,pd_,v.id,v.offset,dst,v.bytes);
    if (rc) retire_=true;
    return rc;
}
bool Native::active(const Sequence& seq) const noexcept {
    return seq.layer<layer_slots && seq.cookie && seq.parity<=1 &&
           seq.parity==(seq.next_step&1) && seq.cookie==epochs_[seq.layer].cookie &&
           seq.next_step==epochs_[seq.layer].next_step;
}
k2rt_status Native::begin(unsigned layer, const void* history, const void* state, Sequence& out) noexcept {
    if (!history || !state || !view(layer,"state").id || cookie_==UINT64_MAX) return K2RT_INVALID;
    auto rc=transfer(layer,"history",history,nullptr);
    if (!rc) rc=transfer(layer,"state",state,nullptr);
    if (rc) return rc;
    epochs_[layer]={++cookie_,0};
    out={cookie_,0,layer,0};
    input_layer_=layer_slots;
    y_cookie_=0;
    return K2RT_OK;
}
k2rt_status Native::upload_x(unsigned layer, const void* x) noexcept {
    if (!x || !view(layer,"x").id || !epochs_[layer].cookie) return K2RT_INVALID;
    input_layer_=layer_slots;
    y_cookie_=0;
    const auto rc=transfer(layer,"x",x,nullptr);
    if (!rc) input_layer_=layer;
    return rc;
}
k2rt_status Native::download_y(const Sequence& seq, void* y) noexcept {
    if (!active(seq) || !seq.next_step || seq.cookie!=y_cookie_ || !y) return K2RT_INVALID;
    return transfer(seq.layer,"y",nullptr,y);
}
k2rt_status Native::end(const Sequence& seq, void* history, void* state) noexcept {
    if (!active(seq) || !seq.next_step || !history || !state) return K2RT_INVALID;
    auto rc=transfer(seq.layer,seq.parity ? "next_history" : "history",nullptr,history);
    if (!rc) rc=transfer(seq.layer,seq.parity ? "next_state" : "state",nullptr,state);
    return rc;
}

k2rt_status Native::step(Sequence& seq, StepReport& result) noexcept {
    result={};
    if (!session_ || retire_ || !active(seq) || input_layer_!=seq.layer || seq.next_step==UINT64_MAX)
        return result.status=K2RT_INVALID;
    const auto& l=*get_layer(seq.layer);
    const auto& shape=shapes[l.shape];
    auto& graph=graphs_[seq.layer][seq.parity];
    y_cookie_=0;
    input_layer_=layer_slots;

    auto fail=[&](k2rt_status status) noexcept {
        result.status=status;
        result.retire_owner=retire_=true;
        k2rt_v04_report report{};
        if (k2rt_v04_report_state(session_,&report)==K2RT_OK && (report.pending_mask&(1u<<pd_)))
            result.drain_status=k2rt_v04_wait(session_,pd_);
        return status;
    };
    k2rt_v04_report before{}, after{};
    auto rc=k2rt_v04_report_state(session_,&before);
    if (rc) return fail(rc);
    if (!idle(before,pd_)) return fail(K2RT_BUSY);
    if (!graph) {
        std::array<k2rt_v04_graph_command,18> commands{};
        if (shape.count+1>commands.size()) return fail(K2RT_INVALID);
        for (std::size_t i=0;i<shape.count;++i) {
            auto& out=commands[i];
            const auto& op=shape.command[seq.parity][i];
            out.kind=K2RT_V04_GRAPH_LAUNCH;
            out.pd=pd_;
            out.id=handles_[op.image];
            out.arg_count=op.count;
            for (std::size_t j=0;j<op.count;++j) {
                const auto& a=op.args[j];
                if (a.kind==K2RT_V04_PTR) {
                    const auto v=subview(arenas_,l,shape.regions[a.region]);
                    if (!v.id || a.value>v.bytes || a.bytes>v.bytes-a.value)
                        return fail(K2RT_INVALID);
                    out.args[j]={v.id,v.offset+a.value,a.bytes,a.kind,0};
                } else {
                    out.args[j]={a.value,0,0,a.kind,0};
                }
            }
        }
        commands[shape.count].kind=K2RT_V04_GRAPH_WAIT;
        commands[shape.count].pd=pd_;
        rc=k2rt_v04_graph_prepare(session_,commands.data(),shape.count+1,&graph,&result.failed_command);
        if (rc || !graph || result.failed_command!=SIZE_MAX) return fail(rc ? rc : K2RT_FAILED);
    }
    // Clearing each output status prevents an unwritten row from validating
    // with bytes left by a previous layer, row or request.
    std::array<uint32_t,1024> status{};
    for (std::size_t i=0;i<shape.nstatus;++i) {
        const auto v=subview(arenas_,l,shape.regions[shape.status[i]]);
        if (!v.id || v.bytes>sizeof(status) || (v.bytes&63)) return fail(K2RT_INVALID);
        rc=k2rt_v04_upload(session_,pd_,v.id,v.offset,status.data(),v.bytes);
        if (rc) return fail(rc);
        result.status_upload_bytes+=v.bytes;
    }
    rc=k2rt_v04_graph_execute(session_,graph,&result.failed_command);
    if (rc || result.failed_command!=SIZE_MAX) return fail(rc ? rc : K2RT_FAILED);
    rc=k2rt_v04_report_state(session_,&after);
    if (rc) return fail(rc);
    if (!idle(after,pd_) || after.launches-before.launches!=shape.count ||
        after.launch_attempts-before.launch_attempts!=shape.count || after.waits-before.waits!=1)
        return fail(K2RT_FAILED);
    result.launches=static_cast<unsigned>(shape.count);
    result.waits=1;
    for (std::size_t i=0;i<shape.nstatus;++i) {
        const auto v=subview(arenas_,l,shape.regions[shape.status[i]]);
        rc=k2rt_v04_download(session_,pd_,v.id,v.offset,status.data(),v.bytes);
        if (rc) return fail(rc);
        ++result.status_reads;
        result.status_download_bytes+=v.bytes;
        for (std::size_t j=0;j<v.bytes/sizeof(uint32_t);++j)
            if (status[j] != (j%16==0 ? 1u : 0u)) {
                std::fprintf(stderr,"K46 invalid layer=%u stage=%s word=%zu status=%u\n",
                    seq.layer,shape.regions[shape.status[i]].role,j,status[j]);
                return fail(K2RT_FAILED);
            }
    }
    epochs_[seq.layer].next_step=++seq.next_step;
    seq.parity^=1;
    y_cookie_=seq.cookie;
    return K2RT_OK;
}
} // namespace gdn46
