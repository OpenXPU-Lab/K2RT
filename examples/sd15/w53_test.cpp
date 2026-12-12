#include "w53_images.h"
#include <functional>

static void rejects(const char *reason,const std::function<void()>& fn) {
    try {fn();}
    catch(const std::runtime_error& error) {
        if(std::string(error.what()).find(reason)!=std::string::npos)return;
        throw;
    }
    throw std::runtime_error(std::string("accepted ")+reason);
}

int main(int argc,char **argv) {
    if(argc!=2)return 2;
    // The archived KL1 q2 files exercise the reader and hash implementation.
    // This control is never a W53 policy or a device submission.
    const w53::RecordedAsset control{"q2",340,8,
        "5e5c947e36ee181febecdc16031a83a9342e9910cd5d011d1aac1b5fecec129e",
        "1ab8f743991ad4768a046a91372694a9c08a165ea0ab4ba3b446faba8fd5411a"};
    const image_route route{IMAGE_EXTERNAL,"k2rt_q2","projection",1,1,0x100,1,64,32,1,4,16,6,0};
    image_policy policy{route,IMAGE_DISPATCH,340,768,control.sha,
        "9758ccaca6aa6659adcc306069b68ff3053a2c0ea09130366f2c53b2e31c65ef"};
    const auto checked=w53::checked_payload(control,argv[1],SHA256,&policy,&route);
    if(checked.entry!="k2rt_q2" || checked.upload.size()!=768)
        throw std::runtime_error("wrong checked byte buffer");
    rejects("compiler provenance", [&]{w53::checked_payload(control,argv[1],SHA256,nullptr,nullptr);});
    rejects("image configuration", [&]{w53::checked_payload(control,nullptr,SHA256,&policy,&route);});
    auto altered=control;
    altered.entry_bytes--;
    rejects("image file extent", [&]{w53::checked_payload(altered,argv[1],SHA256,&policy,&route);});
    altered=control;
    altered.entry_sha=control.sha;
    rejects("image identity", [&]{w53::checked_payload(altered,argv[1],SHA256,&policy,&route);});
    altered=control;
    altered.sha=control.entry_sha;
    rejects("image identity", [&]{w53::checked_payload(altered,argv[1],SHA256,&policy,&route);});
    std::array<image_route,4> wrong_routes{route,route,route,route};
    wrong_routes[0].stage=0;
    wrong_routes[1].pd=0;
    wrong_routes[2].rows=128;
    wrong_routes[3].phase="decode";
    for(const auto& wrong:wrong_routes)
        rejects("image dispatch", [&]{w53::checked_payload(control,argv[1],SHA256,&policy,&wrong);});
    policy.extent_sha=policy.payload_sha;
    rejects("image dispatch", [&]{w53::checked_payload(control,argv[1],SHA256,&policy,&route);});
    for(const auto& asset:w53::assets) {
        unsetenv(asset.option);
        rejects("image configuration", [&]{w53::checked_payload(asset,std::getenv(asset.option),SHA256,nullptr,nullptr);});
    }
    std::puts("W53 host byte and dispatch checks PASS, 15 rejection cases, no SDK linkage");
    return 0;
}
