# SPDX-License-Identifier: Apache-2.0
"""Enable runtime-gated GDN state caching in a staged provider source bundle."""
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent

def apply(files):
    def once(text,old,new):
        if text.count(old)!=1:
            raise ValueError("GDN cache overlay anchor: "+old)
        return text.replace(old,new)
    owner=files["gdn_owner.inc"].decode("utf-8-sig")
    native=files["resident.cpp"].decode("utf-8-sig")
    native=once(native,'#include "gdn46_native.h"','#include "gdn46_native.h"\n#include "gdn_state_cache.h"')
    owner=once(owner,"bool gdn_bound_=false;","""bool gdn_bound_=false;
gdn46::StateCache gdn_state_cache_;
uint64_t gdn_state_hits_[2]{}, gdn_state_upload_saved_[2]{};
static bool gdn_state_cache_enabled() noexcept {
    static const bool enabled=[] {
        const auto* flag=std::getenv("K2RT46_GDN_CACHE_UPLOAD");
        return flag && std::strcmp(flag,"1")==0;
    }();
    return enabled;
}""")
    owner=once(owner,"""    std::vector<float> hout(gdn46::history_bytes/sizeof(float)), sout(gdn46::state_bytes/sizeof(float));
    gdn46::Sequence sequence{};""","""    const bool cache_on=gdn_state_cache_enabled();
    auto cached=gdn_state_cache_.take(il,generation,cache_on && rows==1,history,state);
    auto& sequence=cached.sequence;
    auto& hout=cached.history;
    auto& sout=cached.state;""")
    owner=once(owner,"""    uint64_t launches=0, waits=0, sent=gdn46::state_bytes+gdn46::history_bytes;
    uint64_t received=sent;""","""    constexpr uint64_t state_payload=gdn46::state_bytes+gdn46::history_bytes;
    uint64_t launches=0, waits=0, sent=cached.reuse ? 0 : state_payload;
    uint64_t received=state_payload;""")
    owner=once(owner,'rc(gdn.begin(il,history,state,sequence),"GDN initialize state");',
        'if (!cached.reuse) rc(gdn.begin(il,history,state,sequence),"GDN initialize state");')
    owner=once(owner,"""    } catch (...) {
        ready=false;""","""    } catch (...) {
        gdn_state_cache_.clear();
        ready=false;""")
    owner=once(owner,"""    std::copy(sout.begin(),sout.end(),next_state);
    expected_launches+=launches;""","""    std::copy(sout.begin(),sout.end(),next_state);
    const bool state_hit=cached.reuse;
    if (cache_on) gdn_state_cache_.publish(il,generation,std::move(cached));
    gdn_state_hits_[pd]+=state_hit;
    gdn_state_upload_saved_[pd]+=state_hit ? state_payload : 0;
    expected_launches+=launches;""")
    pattern=r'(\s*std::fprintf\(stderr,"K46GDN layer=.*?U\(elapsed\)\);)'
    matches=list(re.finditer(pattern,owner,re.S))
    if len(matches)!=1:
        raise ValueError("GDN hot receipt anchor")
    pos=matches[0].end()
    owner=owner[:pos]+'''
    if (cache_on)
        std::fprintf(stderr,"K46GDN state layer=%u pd=%u rows=%u hit=%u saved_h2d=%llu\\n",
                     il,pd,rows,unsigned(state_hit),U(state_hit ? state_payload : 0));'''+owner[pos:]
    files["resident.cpp"]=native.encode()
    files["gdn_owner.inc"]=owner.encode()
    files["gdn_state_cache.h"]=(HERE/"gdn"/"gdn_state_cache.h").read_bytes()


if __name__=="__main__":
    src,dst=map(Path,sys.argv[1:])
    material={name:(src/name).read_bytes() for name in ("resident.cpp","gdn_owner.inc")}
    apply(material)
    dst.mkdir()
    for name,data in material.items():
        (dst/name).write_bytes(data)
