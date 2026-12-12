// SPDX-License-Identifier: Apache-2.0
#include "w53_reviewed.h"
#include <cstdio>
#include <exception>

int main(int argc, char **argv) {
    using namespace w53;
    if (argc != 6) {
        std::fprintf(stderr, "usage: provider-bind-check RESIDENT REVERSE FULL CROSS GEGLU\n");
        return 2;
    }
    try {
        FixedProviderAdmission admission(reviewed_images);
        const auto loaded = admission.bind({argv[1], argv[2], argv[3], argv[4], argv[5]}, SHA256);
        const DeviceIdentity owner{0, 0x100, 0};
        constexpr unsigned rows[]{0, 0, 4096, 1024, 512};
        constexpr unsigned keys[]{0, 0, 4096, 77, 0};
        constexpr unsigned width[]{0, 0, 40, 80, 5120};
        constexpr unsigned mode[]{0, 0, 2, 3, 2};
        constexpr size_t args[]{0, 0, 60, 64, 40};
        for (size_t i = 0; i < loaded.size(); ++i) {
            const auto &metadata = reviewed_images[i];
            if (loaded[i].upload.size() != metadata.extent || loaded[i].entry != metadata.entry)
                return 1;
            const Launch route{static_cast<Image>(i), loaded[i].entry.c_str(), metadata.phase, 2,
                               rows[i], keys[i], width[i], mode[i], 4, 8, args[i], metadata.pc};
            if (admission.admit_dispatch(route, {1, 0x100, 0}))
                return 1;
            for (uint32_t n = 0; n < fixed_dispatch_counts[i]; ++n) {
                if (!admission.admit_dispatch(route, owner))
                    return 1;
            }
            if (admission.admit_dispatch(route, owner))
                return 1;
        }
        if (!admission.complete())
            return 1;
        std::puts("PASS five outside image snapshots and 2400 fixed dispatch admissions");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
