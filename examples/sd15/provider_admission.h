// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "w53_images.h"
#include <cstdint>
#include <cstring>

namespace w53 {

struct DeviceIdentity {
    uint32_t pd, pci, model;
};

struct ReviewedImage {
    const char *phase;
    const char *entry;
    uint32_t pc;
    size_t extent;
    const char *extent_sha;
};

struct Launch {
    Image role;
    const char *entry;
    const char *phase;
    uint32_t stage, rows, keys, head_width, mode, clusters, cores;
    size_t argument_bytes;
    uint32_t pc;
};

struct LeaseView {
    uintptr_t base;
    size_t bytes;
};

inline constexpr std::array<uint32_t, 5> fixed_dispatch_counts{{0, 0, 1440, 640, 320}};

inline bool contains(LeaseView lease,uintptr_t address,size_t bytes) noexcept {
    if (!lease.base || !bytes || lease.bytes > UINTPTR_MAX-lease.base || address<lease.base)
        return false;
    const uintptr_t offset=address-lease.base;
    return offset<=lease.bytes && bytes<=lease.bytes-offset;
}

inline bool fixed_w53_shape(const Launch &call) noexcept {
    if (call.stage!=2 || call.clusters!=4 || call.cores!=8)
        return false;
    const auto rows=call.rows, width=call.head_width;
    switch(call.role) {
    case Image::full:
        return rows==4096 && call.keys==4096 && width==40 && call.mode==2 && call.argument_bytes==60;
    case Image::cross:
        return call.keys==77 && call.mode==3 && call.argument_bytes==64 &&
               ((rows==4096 && width==40) || (rows==1024 && width==80) ||
                ((rows==256 || rows==64) && width==160));
    case Image::geglu:
        return call.keys==0 && call.mode==2 && call.argument_bytes==40 &&
               ((rows==8192 && width==1280) || (rows==2048 && width==2560) ||
                ((rows==512 || rows==128) && width==5120));
    default:
        return false;
    }
}

inline image_route as_route(const Launch &call,DeviceIdentity device) noexcept {
    return {IMAGE_EXTERNAL,call.entry,call.phase,call.stage,device.pd,device.pci,call.rows,call.keys,
            call.head_width,call.mode,call.clusters,call.cores,
            static_cast<uint32_t>(call.argument_bytes/4),call.pc};
}

/* Construct the reviewed table from an independently verified image manifest.
 * The backend still owns the physical card, image upload, pointers and the
 * terminal fence. SDK bind-only registration grants no dispatch permission. */
class FixedProviderAdmission {
    const std::array<ReviewedImage,5> images_;
    std::array<uint32_t,5> dispatched_{};
    bool bound_{};

public:
    explicit FixedProviderAdmission(std::array<ReviewedImage,5> images) : images_(images) {}

    RequestImages bind(const std::array<const char*,5> &paths,image_sha256_fn hash) {
        if (bound_)throw std::runtime_error("W53 images already bound");
        RequestImages output;
        for(size_t i=0;i<output.size();++i) {
            const auto &known=images_[i];
            const auto &asset=assets[i];
            const Launch binding{static_cast<Image>(i),known.entry,known.phase,2,0,0,0,0,4,8,0,known.pc};
            const auto route=as_route(binding,{0,0x100,0});
            const image_policy policy{route,IMAGE_BIND_ONLY,asset.bytes,known.extent,asset.sha,known.extent_sha};
            output[i]=checked_payload(asset,paths[i],hash,&policy,&route,IMAGE_BIND_ONLY);
        }
        bound_=true;
        return output;
    }

    bool matches(const Launch &call,DeviceIdentity device) const noexcept {
        const auto i=static_cast<size_t>(call.role);
        if (i>=images_.size() || !fixed_w53_shape(call) || !call.entry || !call.phase ||
            device.pd!=0 || device.pci!=0x100 || device.model!=0)
            return false;
        const auto &known=images_[i];
        if (!known.entry || !known.phase || !known.extent_sha)
            return false;
        Launch approved=call;
        approved.entry=known.entry;
        approved.phase=known.phase;
        approved.pc=known.pc;
        const auto reviewed=as_route(approved,{0,0x100,0});
        const auto actual=as_route(call,device);
        const image_policy policy{reviewed,IMAGE_DISPATCH,assets[i].bytes,known.extent,assets[i].sha,known.extent_sha};
        return image_route_matches(&policy,&actual,IMAGE_DISPATCH)!=0;
    }

    bool admit_dispatch(const Launch &call,DeviceIdentity device) noexcept {
        if (!bound_ || !matches(call,device))
            return false;
        const auto i=static_cast<size_t>(call.role);
        if (dispatched_[i]>=fixed_dispatch_counts[i])
            return false;
        ++dispatched_[i];
        return true;
    }

    const auto &counts() const noexcept {return dispatched_;}
    bool complete() const noexcept {return dispatched_==fixed_dispatch_counts;}
};

}
