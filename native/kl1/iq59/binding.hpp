// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../iq58/iq_route.hpp"
#include "lease59.hpp"
#include <algorithm>
#include <stdexcept>

namespace k2rt::iq59host {
using namespace iq_route;
using Wire=std::array<unsigned char,96>;
using Key=::iq59::Lease;
using Stamp=::iq59::Token;

inline u64 field(const Wire& data,unsigned i){
    u64 value=0;
    for(unsigned j=0;j<8;j++)value|=u64(data.at(i*8+j))<<(8*j);
    return value;
}

enum class Result { stop, original, fallback, hit };
struct Counts { u64 attempts=0,hits=0,fallback=0,stops=0; };

// Owner-serialized. The parent retains the provider, table, original layer policy
// and immutable tensor storage through the last graph reference and execution fence.
class Binding {
    Registry registry;
    Weights weights{};
    Key::Ptr held;
    Wire wire{};
    Counts counts{};
    bool used=false, failed=false, busy=false, retiring=false;
    Result stop(){failed=true;++counts.stops;return Result::stop;}
    // Owner-serialized callbacks can still re-enter this binding. A nested
    // dispatch cancels publication of both results. Keep the table and
    // lease alive until the outer synchronous callback has returned.
    struct Scope {
        Binding& b;
        explicit Scope(Binding& v):b(v){b.busy=true;}
        ~Scope(){b.busy=false;if(b.retiring)b.retire();}
        Scope(const Scope&)=delete;
    };
    bool current() const {
        return !failed && held && Key::valid(held->token) && !failed;
    }
public:
    Counts read() const {return counts;}
    Binding()=default;
    ~Binding(){retire();}
    void retire(){
        if(busy){failed=true;retiring=true;return;}
        retiring=false;
        registry.clear();weights={};held.reset();
    }
    // 'authorized' must come from an independent parent catalog, never the request.
    // The verifier checks all roles and bytes against this specific registration.
    template<class Verify,class Protected>
    bool open(const Wire& request,const Wire& authorized,const Stamp& k,u64 source_bytes,
              const Weights& w,Verify verify,Protected original){
        if(used || busy || failed || request!=authorized || !Key::valid(k) ||
           std::all_of(request.begin()+64,request.end(),[](auto x){return x==0;}) ||
           field(request,0)!=w[0].layer || original(w[0].layer) ||
           field(request,1)<4 || field(request,1)>64 || field(request,2)!=w[0].experts ||
           field(request,3)!=w[0].type || field(request,4)!=w[2].type ||
           field(request,5)!=k.epoch || field(request,6)!=k.reservation ||
           field(request,7)!=k.capacity)return false;
        Scope scope(*this);
        auto pin=std::make_shared<const Key>(k);
        if(!registry.bind(k.epoch,source_bytes,w,verify,true) || !Key::valid(k) || failed){
            registry.clear();return false;
        }
        weights=w;wire=request;held=std::move(pin);used=true;
        return true;
    }
    bool reusable(const Wire& next,const Key::Ptr& live) const {
        return !busy && !failed && held && wire==next && Key::reuse(held,live);
    }
    // Null from the graph adapter means that the parent keeps its original branch.
    template<class Protected>
    bool matches(const Wire& active,const Key::Ptr& lease,unsigned layer,unsigned rows,
                 const Weights& actual,bool plain,Protected original) const {
        if(!plain || original(layer) || !reusable(active,lease) ||
           field(wire,0)!=layer || field(wire,1)!=rows)return false;
        for(unsigned i=0;i<3;i++){
            const auto& a=actual[i];const auto& b=weights[i];
            if(a.role!=b.role || a.layer!=b.layer || a.k!=b.k || a.n!=b.n || a.experts!=b.experts ||
               a.type!=b.type || a.bytes!=b.bytes || a.offset!=b.offset || a.data!=b.data)return false;
        }
        return true;
    }

    // No scheduler or device entry. Reuse the existing Registry to check an entire
    // callback before invoking the parent's host implementation. rc=1 is a
    // guaranteed pre-submit miss, negative or unknown return codes are fatal.
    template<class Pieces,class Offer,class CPU>
    Result dispatch(const Batch& b,float* y,std::size_t words,Pieces pieces,Offer offer,CPU cpu) noexcept {
        try {
            if(busy)return stop();
            Scope scope(*this);
            if(!current() || b.generation!=held->token.epoch)return stop();
            if(b.layer!=field(wire,0) || b.rows!=field(wire,1))return Result::original;
            if(!y || !b.ids || !b.x || !b.coeff || words!=2048*b.rows || b.x_count!=words ||
               b.id_count!=8*b.rows || b.coeff_count!=b.id_count ||
               (std::uintptr_t(y)|std::uintptr_t(b.ids)|std::uintptr_t(b.x)|std::uintptr_t(b.coeff))%4)
                return stop();
            for(unsigned i=0;i<b.id_count;i++)
                if(unsigned(b.ids[i])>=weights[0].experts || !std::isfinite(b.coeff[i]))return stop();
            for(unsigned i=0;i<words;i++)if(!std::isfinite(b.x[i]))return stop();
            std::vector<Block> blocks;
            auto status=registry.choose(b,held->token.capacity,pieces,blocks);
            if(status==Status::invalid || !current())return stop();
            std::vector<float> tmp(words,std::numeric_limits<float>::quiet_NaN());
            int rc=1;
            if(status==Status::ok){
                ++counts.attempts;
                rc=offer(b,static_cast<const std::vector<Block>&>(blocks),tmp.data());
            }
            if(!current() || (rc!=0 && rc!=1))return stop();
            if(rc){
                ++counts.fallback;
                std::fill(tmp.begin(),tmp.end(),std::numeric_limits<float>::quiet_NaN());
                if(!cpu(b,tmp.data()))return stop();
            }
            for(float value:tmp)if(!std::isfinite(value))return stop();
            if(!current())return stop();
            std::memcpy(y,tmp.data(),words*sizeof(float));
            if(!rc)++counts.hits;
            return rc?Result::fallback:Result::hit;
        }catch(...){return stop();}
    }
};
} // namespace k2rt::iq59host
