#pragma once
#include "../../runtime/admission/image_admission.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace w53 {

enum class Image : unsigned { resident, reverse, full, cross, geglu };

struct RecordedAsset {
    const char *option;
    size_t bytes, entry_bytes;
    const char *sha, *entry_sha;
};

// Historical asset identities from the frozen window. They attest a file
// lookup and do not supply a reviewed compiler or dispatch contract.
inline constexpr std::array<RecordedAsset,5> assets{{
    {"SD15_RESIDENT_BIN",4088,22,"c98f2e2b7ceded8512c29a462ce407e929bfcf0aaf91812bc4a2e7b662e726fe",
     "13e72a0b73f4818fb670405a1f287c23bff2fe541e6630725628b79bd38929f3"},
    {"SD15_W25_BIN",4384,28,"61e76713aa5b4f7dd6f40b1b776f489566ad5f3f3774bef6d0fc3e0825ea1c24",
     "5bda629a8eb587d99f229a84f13bec3524b12da7bea832ecefa70b86e27603be"},
    {"SD15_FULLPV_BIN",6000,32,"06170b92dd651df7931e1540ed75844db0f99a54eafa2219c3949bc18eabbaac",
     "5891a90740af85ade4bb66d8b15d076a776743f6182fcf5207268501dd3d3125"},
    {"SD15_CROSS_BIN",4912,32,"caf596e14c704a1d56419ca7a85c22677b50334da14d2a32d6fb4ec98e09d4cc",
     "bddf1338d6f6015a793a396c5c3c569de15cb169453ec9fd33074f06b116c440"},
    {"SD15_GEGLU_BIN",1624,23,"7ba12c83853d3d4463837f0392abe5e06ddb5399bd6ecac02a455a860034467b",
     "b4a4054b59656cf90146d0d2d3d258eae6fa631e9564b86476423542a3ae0896"}
}};

inline std::vector<unsigned char> snapshot(const std::string& path,size_t length) {
    const int fd=::open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
    if(fd<0)throw std::runtime_error("W53 image file missing "+path);
    struct stat st{};
    if(::fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size<0 || static_cast<size_t>(st.st_size)!=length){
        ::close(fd);
        throw std::runtime_error("W53 image file extent "+path);
    }
    std::FILE *file=::fdopen(fd,"rb");
    if(!file){
        ::close(fd);
        throw std::runtime_error("W53 image file open "+path);
    }
    const auto close_file = [](std::FILE *stream) noexcept { std::fclose(stream); };
    std::unique_ptr<std::FILE,decltype(close_file)> handle(file,close_file);
    std::vector<unsigned char> bytes(length);
    if(std::fread(bytes.data(),1,length,file)!=length || std::fgetc(file)!=EOF || std::ferror(file))
        throw std::runtime_error("W53 image file read "+path);
    return bytes;
}

struct Payload {
    std::string entry;
    std::vector<unsigned char> upload;
};

inline Payload checked_payload(const RecordedAsset& asset,const char *path,image_sha256_fn hash,
                               const image_policy *reviewed,const image_route *actual,
                               image_use use=IMAGE_DISPATCH) {
    if(!path|| !*path || asset.bytes==0 || asset.bytes+512>=16384 || !asset.entry_bytes ||
       asset.entry_bytes>256)
        throw std::runtime_error(std::string("W53 image configuration ")+asset.option);
    auto bytes=snapshot(std::string(path)+".bin",asset.bytes);
    auto symbol=snapshot(std::string(path)+".entry",asset.entry_bytes);
    if(!image_hash_matches_with(bytes.data(),bytes.size(),asset.sha,hash) ||
       !image_hash_matches_with(symbol.data(),symbol.size(),asset.entry_sha,hash))
        throw std::runtime_error(std::string("W53 image identity ")+asset.option);
    if(symbol.back()=='\n')symbol.pop_back();
    const std::string entry(symbol.begin(),symbol.end());
    if(entry.empty() || entry.find_first_not_of("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz")!=std::string::npos)
        throw std::runtime_error(std::string("W53 image entry ")+asset.option);
    if(!reviewed||!actual)throw std::runtime_error(std::string("W53 compiler provenance unavailable ")+asset.option);
    auto binding=*actual;
    binding.entry=entry.c_str();
    bytes.resize(((asset.bytes+255)&~size_t(255))+256,0);
    if(binding.origin!=IMAGE_EXTERNAL ||
       !image_admits_with(reviewed,&binding,use,bytes.data(),asset.bytes,bytes.size(),hash))
        throw std::runtime_error(std::string("W53 image dispatch rejected ")+asset.option);
    return Payload{entry,std::move(bytes)};
}

using RequestImages=std::array<Payload,assets.size()>;

inline RequestImages check_request(image_sha256_fn hash) {
    RequestImages out;
    for(size_t i=0;i<assets.size();++i) {
        const auto& asset=assets[i];
        // No compiler-derived W53 policy could be established from local evidence.
        out[i]=checked_payload(asset,std::getenv(asset.option),hash,nullptr,nullptr);
    }
    return out;
}

inline const Payload& get(const RequestImages& images,Image id) {
    return images.at(static_cast<unsigned>(id));
}

} // namespace w53
