#pragma once
#include <string>
#include <cstdint>

// Private CLI evidence. A zero profile in the public sample means that no
// measurements from this call can be used for subsequent scheduling.
namespace pipeline {
struct Host {
    std::string kind,build,bdf,boot_id,driver,rust,xre,xdnn;
    uint8_t digest[32]{};
    bool available=false;
};
Host inspect_host(const char *bdf) noexcept;
}
