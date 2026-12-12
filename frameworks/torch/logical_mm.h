#pragma once
#include "k2rt_card.h"
#include <ATen/ATen.h>
#include <cmath>
#include <cstring>
#include <string>
#include <tuple>

namespace logical_mm {
// Caller-thread state only. The queue runs on a different thread, so copy the
// budget into the request and publish a receipt only after the final upload.
struct Report {
  uint64_t budget=0;
  k2rt_card_receipt_v1 load{},run{};
};
inline thread_local uint64_t budget=0;
inline thread_local Report last{};
inline void set_budget(int64_t bytes) {
  TORCH_CHECK(bytes==0 || bytes>=2,"K2RT invalid card budget");
  budget=static_cast<uint64_t>(bytes);
}

inline void check_shape(int64_t m,int64_t k,int64_t n) {
  constexpr uint64_t limit=2ull*INT32_MAX;
  TORCH_CHECK(m>0 && n>0 && m<=UINT32_MAX && n<=UINT32_MAX && k>0 && k<=4096 &&
              !(m%32) && !(n%128) && !(k%128) &&
              uint64_t(m)*k<=limit && uint64_t(k)*n<=limit && uint64_t(m)*n<=limit,
              "K2RT _int_mm unsupported dimensions for logical card");
}

inline int magnitude(const at::Tensor &t) {
  int peak=0;
  auto data=t.const_data_ptr<int8_t>();
  for(int64_t i=0;i<t.numel();++i) peak=std::max(peak,std::abs(int(data[i])));
  return peak;
}

inline void run(const at::Tensor &x,const at::Tensor &w,at::Tensor &y,Report &report) {
  const uint32_t m=x.size(0),k=x.size(1),n=w.size(0);
  int mx=magnitude(x),mw=magnitude(w);
  TORCH_CHECK(mx<=127 && mw<=127 && k*mx*mw<=(1u<<24),
              "K2RT _int_mm outside logical card INT8 exact range");
  k2rt_card_api_v1 api{};
  k2rt_request req{1,0,0,0,sizeof api};
  uint32_t written=0;
  auto rc=k2rt_card_get_api(&req,&api,&written);
  TORCH_CHECK(!rc && written==sizeof api && api.major==1 && !api.minor &&
              api.bytes==written && !api.reserved && api.open && api.load && api.run &&
              api.receipt && api.close,"K2RT card ABI mismatch ",rc);
  auto xp=x.const_data_ptr<int8_t>(),wp=w.const_data_ptr<int8_t>();
  auto yp=y.mutable_data_ptr<float>();
  auto xb=x.nbytes(),wb=w.nbytes(),yb=y.nbytes();
  k2rt_card *card=nullptr;
  rc=api.open(0,&card);
  TORCH_CHECK(!rc && card,"K2RT card open ",rc);
  // The V1 ABI accepts per-domain ceilings. Split a caller's total FC arena
  // budget equally. No pinning, shard selection, or external tensor slicing.
  uint64_t cap=report.budget/2;
  const k2rt_card_options_v1 opts{K2RT_CARD_AUTO,K2RT_CARD_ANY_PD,0,K2RT_CARD_COLD,{cap,cap}};
  // No throwing calls between open and close. Preserve both statuses.
  const char *stage="load";
  rc=api.load(card,m,n,k,wp,wb,&opts);
  if(!rc) {
    stage="load receipt";
    rc=api.receipt(card,&report.load);
  }
  if(!rc) {
    stage="run";
    rc=api.run(card,xp,xb,yp,yb);
  }
  if(!rc) {
    stage="run receipt";
    rc=api.receipt(card,&report.run);
  }
  int close_rc=api.close(&card);
  TORCH_CHECK(!rc && !close_rc && !card,"K2RT _int_mm card ",stage," ",rc,", close ",close_rc);
  const auto &l=report.load,&r=report.run;
  const auto &p=r.plan;
  TORCH_CHECK(l.operation==K2RT_CARD_LOAD && !l.output_ready &&
              r.operation==K2RT_CARD_RUN && r.output_ready && r.sequence>l.sequence &&
              !std::memcmp(&l.plan,&p,sizeof p) && p.count>0 && p.count<=2 &&
              !p.ordinal && p.m==m && p.k==k && p.n==n && !p.bdf[12],
              "K2RT _int_mm invalid card receipt");
  for(uint32_t i=0;i<p.count;++i) {
    const auto &a=l.owners[i],&b=r.owners[i];
    TORCH_CHECK(!a.status && !b.status && !a.sdk && !b.sdk && !a.launches && b.launches==1 &&
                a.pid==b.pid && a.pd==b.pd && b.pd==p.shards[i].pd &&
                (!cap || b.capacity<=cap),"K2RT _int_mm invalid owner completion");
  }
}

inline void convert(const at::Tensor &y,at::Tensor &out) {
  auto src=y.const_data_ptr<float>();
  auto dst=out.mutable_data_ptr<int32_t>();
  for(int64_t i=0;i<y.numel();++i) {
    float v=src[i];
    TORCH_CHECK(std::abs(v)<=float(1u<<24) && std::trunc(v)==v,
                "K2RT _int_mm invalid FP32 integer result at ",i);
    dst[i]=static_cast<int32_t>(v);
  }
}

using Fields=c10::Dict<std::string,int64_t>;
inline std::tuple<std::string,Fields> receipt() {
  const auto &p=last.run.plan;
  TORCH_CHECK(p.count,"K2RT no successful logical _int_mm on this thread");
  Fields d;
  d.insert("budget",last.budget);
  d.insert("ordinal",p.ordinal);
  d.insert("m",p.m); d.insert("n",p.n); d.insert("k",p.k);
  d.insert("axis",p.axis); d.insert("count",p.count);
  d.insert("storage_pd",1);
  d.insert("storage_d2h",(uint64_t(p.m)+p.n)*p.k);
  d.insert("storage_h2d",uint64_t(p.m)*p.n*4);
  d.insert("transpose_bytes",uint64_t(p.n)*p.k);
  d.insert("converted_elements",uint64_t(p.m)*p.n);
  for(uint32_t i=0;i<p.count;++i) {
    const auto &s=p.shards[i];
    auto key=std::to_string(i)+".";
    d.insert(key+"pd",s.pd); d.insert(key+"m0",s.m0); d.insert(key+"n0",s.n0);
    d.insert(key+"m",s.m); d.insert(key+"n",s.n);
    d.insert(key+"arena",s.arena_bytes);
    d.insert(key+"load_h2d",last.load.owners[i].h2d_bytes);
    const auto &o=last.run.owners[i];
    d.insert(key+"pid",o.pid); d.insert(key+"status",o.status); d.insert(key+"sdk",o.sdk);
    d.insert(key+"launches",o.launches); d.insert(key+"run_h2d",o.h2d_bytes);
    d.insert(key+"run_d2h",o.d2h_bytes);
    d.insert(key+"compute_begin",o.compute_begin); d.insert(key+"compute_end",o.compute_end);
  }
  return {p.bdf,d};
}
} // namespace logical_mm
