// SPDX-License-Identifier: Apache-2.0
#include "provider_admission.h"
#include <cassert>
#include <cstdio>

int main() {
    using namespace w53;
    const std::array<ReviewedImage,5> reviewed{{
        {"resident","resident",0,4352,"selftest"}, {"reverse","reverse",0,4864,"selftest"},
        {"full","full",0,6400,"selftest"}, {"cross","cross",0,5376,"selftest"},
        {"geglu","geglu",0,2048,"selftest"}
    }};
    FixedProviderAdmission provider(reviewed);
    const DeviceIdentity pd0{0,0x100,0};
    const Launch full{Image::full,"full","full",2,4096,4096,40,2,4,8,60,0};
    auto wrong=full;
    wrong.argument_bytes=61;
    assert(!provider.matches(wrong,pd0));
    wrong=full;
    wrong.pc=4;
    assert(!provider.matches(wrong,pd0));
    wrong=full;
    wrong.stage=1;
    assert(!provider.matches(wrong,pd0));
    wrong=full;
    wrong.role=Image::resident;
    assert(!provider.matches(wrong,pd0));
    wrong=full;
    wrong.entry="cross";
    assert(!provider.matches(wrong,pd0));
    wrong=full;
    wrong.phase="cross";
    assert(!provider.matches(wrong,pd0));
    assert(!provider.matches(full,{1,0x100,0}));
    assert(!provider.matches(full,{0,0x200,0}));
    assert(!provider.matches(full,{0,0x100,1}));
    assert(contains({4096,256},4160,192));
    assert(!contains({4096,256},4160,193));
    assert(!contains({4096,256},4000,4));
    assert(!contains({UINTPTR_MAX-3,16},UINTPTR_MAX-3,4));
    assert(provider.matches(full,pd0));
    assert(!provider.admit_dispatch(full,pd0));
    assert(!provider.complete());
    const Launch cross{Image::cross,"cross","cross",2,1024,77,80,3,4,8,64,0};
    const Launch geglu{Image::geglu,"geglu","geglu",2,512,0,5120,2,4,8,40,0};
    assert(provider.matches(cross,pd0));
    assert(provider.matches(geglu,pd0));
    assert((provider.counts()==std::array<uint32_t,5>{}));
    std::puts("PASS portable W53 dispatch and lease admission");
}
