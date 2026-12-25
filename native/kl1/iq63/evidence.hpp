// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <stdexcept>
#include <utility>

namespace k2rt::iq63 {
struct Evidence {
    std::string application,session,subject,key;
    bool same(const Evidence& x) const {
        return application==x.application && session==x.session && subject==x.subject && key==x.key;
    }
};

// Digest is the existing parent's SHA256 implementation. All integers LE,
// all SHA256 values exactly 64 lowercase ASCII bytes. No process addresses
// are interpreted from this representation.
template<class Digest>
class Compare {
    Digest h;
public:
    explicit Compare(const Evidence& e) {
        constexpr char tag[]="K2RT-IQ63-B-v1";
        h.add(tag,sizeof(tag)-1);
        hex(e.application);hex(e.session);hex(e.subject);
    }
    void number(std::uint64_t n) {
        unsigned char b[8];
        for(auto& c:b){c=static_cast<unsigned char>(n);n>>=8;}
        h.add(b,sizeof b);
    }
    void hex(const std::string& s) {
        if(s.size()!=64 || s.find_first_not_of("0123456789abcdef")!=std::string::npos)
            throw std::runtime_error("invalid IQ evidence");
        h.add(s.data(),64);
    }
    void image(unsigned i,const std::string& name,std::uint64_t bytes,const std::string& sha) {
        if(name.empty() || name.find('\0')!=std::string::npos)
            throw std::runtime_error("invalid IQ name");
        number(i);number(name.size());h.add(name.data(),name.size());number(bytes);hex(sha);
    }
    bool matches(const Evidence& e) { return h.finish()==e.key; }
};
} // namespace k2rt::iq63
