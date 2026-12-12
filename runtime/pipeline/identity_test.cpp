// Offline only. No XRE or XDNN calls. Link the production object and
// independently compare the hashes of its mapped code with the build inputs.
#include "host.h"
#include <iostream>
#include <cassert>

int main(int argc,char **argv) {
    assert(argc==4);
    for(int i=0;i<2;i++) {
        const auto h=pipeline::inspect_host("0000:01:00.0");
        std::cout<<"probe "<<i<<" rust "<<h.rust<<" xre "<<h.xre<<" xdnn "<<h.xdnn
                 <<" driver_present "<<!h.driver.empty()<<" available "<<h.available<<std::endl;
        assert(h.kind=="device" && h.rust==argv[1] && h.xre==argv[2] && h.xdnn==argv[3]);
        if(h.driver.empty()) assert(!h.available);
    }
    auto other=pipeline::inspect_host("0000:02:00.0");
    assert(!other.available);
    std::cout<<"PASS mapped object hashes, repeat lookup, rejected other BDF"<<std::endl;
}
