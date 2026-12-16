// SPDX-License-Identifier: Apache-2.0
#include "gdn_capture.h"
#include <cassert>
#include <filesystem>
#include <fstream>
#include <vector>
int main(int argc,char** argv) {
    assert(argc==2);
    namespace fs=std::filesystem;
    const fs::path dir(argv[1]);
    assert(fs::is_empty(dir));
    ::setenv("K2RT46_GDN_CAPTURE",dir.c_str(),1);
    ::setenv("K2RT46_GDN_CAPTURE_LAYERS","3",1);
    std::vector<float> x(2048,1), r(24576,2), s(524288,3);
    k2rt46_eval::Capture capture;
    assert(!capture.begin(0,1,x.data(),r.data(),s.data()).stream);
    { std::ofstream arm(dir/"arm"); assert(arm); }
    assert(!capture.begin(0,2,x.data(),r.data(),s.data()).stream);
    assert(!capture.begin(1,1,x.data(),r.data(),s.data()).stream);
    for (unsigned layer=0;layer<3;++layer) {
        auto record=capture.begin(layer,1,x.data(),r.data(),s.data());
        assert(record.stream);
        capture.finish(record,r.data(),r.data(),s.data());
        char name[24]; std::snprintf(name,sizeof(name),"l%02u.gdn",layer);
        assert(fs::file_size(dir/name)==4407324);
        std::ifstream file(dir/name,std::ios::binary);
        float value=0;
        file.seekg(28+8192+98304);
        assert(file.read(reinterpret_cast<char*>(&value),sizeof(value)) && value==3);
    }
    assert(fs::exists(dir/"complete"));
    assert(!capture.begin(0,1,x.data(),r.data(),s.data()).stream);
    k2rt46_eval::Capture stuck;
    bool refused=false;
    try { stuck.begin(0,1,x.data(),r.data(),s.data()); }
    catch(const std::runtime_error&) { refused=true; }
    assert(refused);
}
